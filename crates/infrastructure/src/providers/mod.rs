//! The built-in providers, each speaking one backend's wire format.
//!
//! Every module here implements the domain provider traits (`InferenceProvider` / `AuthProvider`), so a harness
//! treats them alike. Which ones exist depends on features: `native-providers`
//! gates the reqwest-backed ones, `local` the server profiles.
//!
//! `http` is private on purpose — shared request plumbing, not API.

mod http;
#[cfg(feature = "local")]
pub mod local;
pub mod openai_compatible;

#[cfg(feature = "local")]
pub use local::{
    LocalBackend, LocalHealth, LocalProfile, discover_local_backends, discover_local_ready,
};
pub use openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider};
