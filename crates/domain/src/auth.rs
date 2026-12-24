//! Authentication and provider identity value objects.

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthState {
    /// No credential is present; a login flow would help.
    LoggedOut,
    /// A credential is present and believed usable.
    LoggedIn,
    /// A credential was present but has expired; refreshing is the fix.
    Expired,
    /// The provider cannot tell.
    Unknown,
    /// The provider works without credentials.
    NotRequired,
}

/// Options passed to a login flow.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoginOptions {
    /// If true, a provider may hand a spawned CLI the harness's stdin.
    pub interactive: bool,
    /// If true, a human is present and can act on a URL the flow returns.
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
