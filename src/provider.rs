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
    /// Stable provider id (e.g. "anthropic", "openrouter", "llamacpp").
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
/// The exact login flow is provider-specific (API key, OAuth device code, CLI
/// token). This trait gives harnesses a common place to query status and obtain
/// actionable instructions.
#[async_trait]
pub trait AuthProvider: Send + Sync {
    async fn auth_status(&self) -> Result<AuthStatus>;

    /// Start or describe a login flow.
    ///
    /// For API-key providers this typically returns an instruction to set an env var.
    /// For device-code/OAuth providers it may return a URL + code.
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

/// Serialize typed auth diagnostics into the map [`AuthStatus::details`] carries.
///
/// Providers declare their keys as struct fields so a typo is a compile error
/// rather than a diagnostic that silently never appears.
#[cfg(feature = "native-providers")]
pub(crate) fn details_map(details: &impl Serialize) -> BTreeMap<String, serde_json::Value> {
    match serde_json::to_value(details) {
        Ok(serde_json::Value::Object(map)) => map.into_iter().collect(),
        // A struct of strings and bools cannot serialize to anything else. If it
        // ever does, keep the status usable rather than failing the whole check
        // over diagnostics.
        _ => BTreeMap::new(),
    }
}

/// A login flow that failed in the background, after `login()` had returned.
#[cfg(feature = "native-providers")]
pub(crate) struct BackgroundLoginError {
    /// Capitalized name of the flow that failed, e.g. `Device` or `Browser`.
    pub flow: &'static str,
    /// What went wrong.
    pub message: String,
}

/// An auth decision on its way to becoming an [`AuthStatus`].
///
/// Providers assemble the state, message, user and diagnostics here so the rule
/// about failed background logins lives in one place instead of being repeated,
/// near-verbatim, in every provider's `auth_status`.
#[cfg(feature = "native-providers")]
pub(crate) struct AuthCheck {
    state: AuthState,
    message: Option<String>,
    user: Option<String>,
    details: BTreeMap<String, serde_json::Value>,
}

#[cfg(feature = "native-providers")]
impl AuthCheck {
    /// Start a check at `state`, with no message, user or diagnostics yet.
    pub(crate) fn new(state: AuthState) -> Self {
        Self {
            state,
            message: None,
            user: None,
            details: BTreeMap::new(),
        }
    }

    /// Explain the state in words a harness can show the user.
    pub(crate) fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = Some(message.into());
        self
    }

    /// Attach the account label the provider reported, if any.
    pub(crate) fn with_user(mut self, user: Option<String>) -> Self {
        self.user = user;
        self
    }

    /// Attach the diagnostics built for this provider.
    pub(crate) fn with_details(mut self, details: BTreeMap<String, serde_json::Value>) -> Self {
        self.details = details;
        self
    }

    /// Package the check, folding in a failed background login if there is one.
    ///
    /// The failure always lands in `details`. It also rewrites the message when
    /// the human is not logged in, because in that case the failure is the thing
    /// they need to know — not a footnote. When they *are* logged in the state
    /// stands and the failure stays diagnostics-only.
    pub(crate) fn finish(
        self,
        provider: &str,
        login_error: Option<BackgroundLoginError>,
    ) -> AuthStatus {
        let Self {
            state,
            mut message,
            user,
            mut details,
        } = self;
        if let Some(error) = login_error {
            details.insert("login_error".to_owned(), serde_json::json!(error.message));
            if state != AuthState::LoggedIn {
                message = Some(match message {
                    Some(existing) => format!(
                        "{existing} (last {} login failed: {})",
                        error.flow.to_lowercase(),
                        error.message
                    ),
                    None => format!("{} login failed: {}", error.flow, error.message),
                });
            }
        }
        AuthStatus {
            provider: provider.to_owned(),
            state,
            user,
            message,
            details,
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

#[cfg(all(test, feature = "native-providers"))]
mod tests {
    use super::*;

    fn login_error(flow: &'static str, message: &str) -> BackgroundLoginError {
        BackgroundLoginError {
            flow,
            message: message.to_owned(),
        }
    }

    #[test]
    fn finish_packages_the_check_unchanged_without_a_login_error() {
        let status = AuthCheck::new(AuthState::LoggedIn)
            .with_message("key configured")
            .with_user(Some("mike".to_owned()))
            .finish("anthropic", None);
        assert_eq!(status.provider, "anthropic");
        assert_eq!(status.state, AuthState::LoggedIn);
        assert_eq!(status.message.as_deref(), Some("key configured"));
        assert_eq!(status.user.as_deref(), Some("mike"));
        assert!(status.details.is_empty());
    }

    #[test]
    fn a_failed_login_becomes_the_message_when_not_logged_in() {
        let status = AuthCheck::new(AuthState::LoggedOut)
            .finish("anthropic", Some(login_error("Browser", "timeout")));
        assert_eq!(
            status.message.as_deref(),
            Some("Browser login failed: timeout")
        );
        assert_eq!(
            status.details.get("login_error"),
            Some(&serde_json::json!("timeout"))
        );
    }

    #[test]
    fn a_failed_login_is_appended_to_an_existing_message() {
        let status = AuthCheck::new(AuthState::Unknown)
            .with_message("CLI found")
            .finish("copilot", Some(login_error("Device", "expired")));
        assert_eq!(
            status.message.as_deref(),
            Some("CLI found (last device login failed: expired)")
        );
    }

    #[test]
    fn a_failed_login_leaves_the_message_alone_when_logged_in() {
        let status = AuthCheck::new(AuthState::LoggedIn)
            .with_message("key configured")
            .finish("anthropic", Some(login_error("Browser", "timeout")));
        assert_eq!(status.message.as_deref(), Some("key configured"));
        assert_eq!(
            status.details.get("login_error"),
            Some(&serde_json::json!("timeout"))
        );
    }

    #[test]
    fn details_map_omits_unset_fields_and_keeps_set_ones() {
        #[derive(Default, Serialize)]
        struct Details {
            set: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            unset: Option<String>,
        }
        let map = details_map(&Details {
            set: true,
            ..Default::default()
        });
        assert_eq!(map.len(), 1);
        assert_eq!(map.get("set"), Some(&serde_json::json!(true)));
    }
}
