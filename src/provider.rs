//! The two traits a backend implements to join Scoville.
//!
//! [`InferenceProvider`] is the send-a-request half: list models and run a
//! [`ChatRequest`]. [`AuthProvider`] is the credential half: report status and
//! drive a login flow. They are separate on purpose, because plenty of
//! backends can infer with an environment key but have no interactive sign-in
//! to offer, and a harness should not have to pretend otherwise.
//!
//! Implementing these is how you wrap an SDK Scoville does not ship — the
//! crate talks to your type through these traits and never reaches past them.

use crate::{
    error::Result,
    types::{ChatRequest, ChatResponse, ModelInfo},
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Static information about a provider. Useful for harness UIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderInfo {
    pub id: String,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Whether this provider usually needs user auth/login.
    pub requires_auth: bool,
    /// Human-facing auth hint (env var, device code, API key, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth_hint: Option<String>,
    /// Base URL if applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// The main provider abstraction.
///
/// Implement this trait to plug a new inference backend into the unified API.
#[async_trait]
pub trait InferenceProvider: Send + Sync {
    /// Stable provider id (e.g. "llamacpp", "strata", "my-vllm").
    fn id(&self) -> &str;

    /// Human-readable name.
    fn display_name(&self) -> &str {
        self.id()
    }

    /// Provider metadata for UIs/harnesses.
    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            id: self.id().to_owned(),
            display_name: self.display_name().to_owned(),
            capabilities: Vec::new(),
            requires_auth: false,
            auth_hint: None,
            base_url: None,
            metadata: BTreeMap::new(),
        }
    }

    /// List models known/available for this provider.
    ///
    /// Providers that cannot enumerate models should return an empty list or a
    /// single configured default model.
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;

    /// Perform a non-streaming chat completion.
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;

    /// Optional streaming chat completion.
    ///
    /// The default implementation reports that streaming is unsupported.
    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, _request: ChatRequest) -> Result<crate::streaming::EventStream> {
        Err(crate::error::Error::Unsupported(format!(
            "provider '{}' does not support streaming",
            self.id()
        )))
    }
}

/// A provider that can report login/auth status and optionally help a harness
/// perform login.
///
/// The exact login flow is provider-specific (API key, device code, external).
/// This trait gives harnesses a common place to query status and obtain
/// actionable instructions.
#[async_trait]
pub trait AuthProvider: Send + Sync {
    async fn auth_status(&self) -> Result<AuthStatus>;

    /// Start or describe a login flow.
    ///
    /// For API-key providers this typically returns an instruction to set an env var.
    /// For device-code providers it may return a URL + code.
    async fn login(&self, _options: LoginOptions) -> Result<LoginAction>;

    /// Logout / clear local credentials if the provider stores them.
    async fn logout(&self) -> Result<()> {
        Err(crate::error::Error::Unsupported(
            "logout not supported by this provider".to_owned(),
        ))
    }
}

/// Authentication status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthStatus {
    /// Provider id this status describes.
    pub provider: String,
    /// Whether credentials are usable.
    pub state: AuthState,
    /// Account or subscription label, when the provider reports one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Human-readable explanation, e.g. what to set to log in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Provider-specific diagnostics.
    ///
    /// Keys are chosen per provider and are not a stable schema: treat this as
    /// display information, not something to branch on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: BTreeMap<String, serde_json::Value>,
}

impl AuthStatus {
    /// A status where the provider could not be determined either way.
    pub fn unknown(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            state: AuthState::Unknown,
            user: None,
            message: None,
            details: BTreeMap::new(),
        }
    }
}

/// Whether a provider has usable credentials.
///
/// The variants split on *who is at fault*, which is what a harness needs in
/// order to decide whether to prompt for a login.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthState {
    /// No credential is present; a login flow would help.
    LoggedOut,
    /// A credential is present and believed usable.
    LoggedIn,
    /// A credential was present but has expired; refreshing is the fix.
    Expired,
    /// The provider cannot tell. Used when a check is inconclusive rather
    /// than negative — a CLI that exists but whose sign-in state is not
    /// readable, for instance. Not the same as logged out.
    Unknown,
    /// The provider works without credentials, such as an unauthenticated
    /// local server. Nothing to log into.
    NotRequired,
}

/// Options passed to a login flow.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoginOptions {
    /// If true, a provider may hand a spawned CLI the harness's stdin.
    ///
    /// This is about the *child process*, not the user: a harness holding the
    /// terminal in raw mode must leave it false, or the CLI fights the input
    /// editor for every keystroke. Use [`Self::human_present`] to say whether
    /// someone is there to act on a URL.
    pub interactive: bool,
    /// If true, a human is present and can act on a URL the flow returns.
    ///
    /// Browser and device-code flows need this and nothing else — they spawn no
    /// child and read no stdin. Impplied by `interactive`, which used to mean
    /// both things at once.
    #[serde(default)]
    pub human_present: bool,
    /// Provider-specific options.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// An action/instruction a harness can present to the user.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LoginAction {
    /// No login needed.
    None { message: String },
    /// Show an instruction (e.g. set env var).
    Instruction { message: String },
    /// Device-code / browser login.
    DeviceCode {
        message: String,
        verification_url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        user_code: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        details: BTreeMap<String, serde_json::Value>,
    },
    /// Provider opened/handled auth externally.
    External { message: String },
}
