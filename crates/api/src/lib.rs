//! # Scoville
//!
//! One common Rust API for local AI inference.
//!
//! This crate is the stable facade over the internal clean-architecture layers:
//! - `scoville-domain` (value objects, ports, pure rules)
//! - `scoville-application` (use-case orchestration)
//! - `scoville-infrastructure` (HTTP/SSE/local adapters)

pub use scoville_application as application;
pub use scoville_domain as domain;
#[cfg(feature = "native-providers")]
pub use scoville_infrastructure as infrastructure;

pub use scoville_domain::auth::{AuthState, AuthStatus, LoginAction, LoginOptions, ProviderInfo};
pub use scoville_domain::chat::{
    ChatRequest, ChatResponse, Content, ContentPart, FinishReason, Message, ModelCapability,
    ModelInfo, RESPONSE_WARNINGS_KEY, Reasoning, ReasoningEffort, ResponseFormat, Role,
    StreamEvent, ToolCall, ToolChoice, ToolDefinition, Usage,
};
pub use scoville_domain::context::{ContextGauge, ModelLimits};
pub use scoville_domain::cost::{
    CostGap, CostLedger, ModelPricing, PriceTier, UsageCost, calculate_cost,
};
pub use scoville_domain::error::{Error, Result};
#[cfg(feature = "streaming")]
pub use scoville_domain::port::EventStream;
pub use scoville_domain::port::{AuthProvider, InferenceProvider};
mod client_facade;
pub use client_facade::{Client, HarnessSnapshot};

// Backward-compatible module paths.
pub mod error {
    pub use scoville_domain::error::*;
}
pub mod cost {
    pub use scoville_domain::cost::*;
}
pub mod provider {
    pub use scoville_domain::auth::*;
    pub use scoville_domain::port::*;
}
pub mod types {
    #[allow(unused_imports)]
    pub use scoville_domain::chat::*;
    #[allow(unused_imports)]
    pub use scoville_domain::context::*;
}
pub mod client {
    pub use crate::client_facade::*;
}

#[cfg(feature = "native-providers")]
pub mod providers {
    pub use scoville_infrastructure::providers::*;
}

#[cfg(feature = "streaming")]
pub mod streaming {
    pub use scoville_domain::chat::StreamEvent;
    pub use scoville_domain::port::EventStream;
    pub use scoville_infrastructure::streaming::{SseDecoder, SseEvent, sse_events};
}

/// The README's examples are compiled as doctests.
#[cfg(all(
    doctest,
    feature = "native-providers",
    feature = "streaming",
    feature = "local"
))]
#[doc = include_str!("../../../README.md")]
pub struct ReadmeExamples;
