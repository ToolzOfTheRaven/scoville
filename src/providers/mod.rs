//! The built-in providers, each speaking one backend's wire format.
//!
//! Every module here implements the [`crate::provider`] traits, so a harness
//! treats them alike. Which ones exist depends on features: `native-providers`
//! gates the reqwest-backed ones, `local` the server profiles, `copilot` the
//! native SDK adapter.
//!
//! `http` is private on purpose — shared request plumbing, not API.

pub mod anthropic;
pub mod copilot;
#[cfg(feature = "copilot")]
pub mod copilot_native;
mod http;
#[cfg(feature = "local")]
pub mod local;
pub mod openai_compatible;
pub mod openrouter;

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use copilot::{CopilotConfig, CopilotMode, CopilotProvider};
#[cfg(feature = "copilot")]
pub use copilot_native::{
    CopilotCliStatus, CopilotNativeProvider, CopilotSessionAdapter, copilot_cli_version,
    detect_copilot_cli, register_copilot_adapter,
};
#[cfg(feature = "local")]
pub use local::{
    LocalBackend, LocalHealth, LocalProfile, discover_local_backends, discover_local_ready,
};
pub use openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider};
pub use openrouter::{OpenRouterConfig, OpenRouterProvider};
