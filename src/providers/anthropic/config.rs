//! Anthropic settings: endpoints, defaults and the knobs that override them.
//!
//! Kept apart from [`super::auth`] so the credential logic can stay focused on
//! resolving a token, while everything a caller configures lives here. The
//! constants at the top are the protocol defaults Anthropic requires.

use crate::redact::redacted_debug;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Default Claude Code OAuth token refresh endpoint.
pub(super) const CLAUDE_OAUTH_TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
/// Public Anthropic OAuth client id used by Claude Code CLI logins.
pub(super) const CLAUDE_OAUTH_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
/// Beta headers required when using a Claude subscription OAuth token.
pub(super) const CLAUDE_OAUTH_BETAS: &str = "claude-code-20250219,oauth-2025-04-20";
/// Claude CLI version reported when the config does not name one.
pub(super) const DEFAULT_CLAUDE_CLI_VERSION: &str = "2.1.0";
/// `max_tokens` used when the caller did not set one.
pub(super) const DEFAULT_MAX_TOKENS: u32 = 1024;

/// Configuration for the Anthropic Messages API.
#[derive(Clone, Serialize, Deserialize)]
pub struct AnthropicConfig {
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    pub base_url: String,
    pub default_model: String,
    pub api_version: String,
    pub auth_hint: Option<String>,
    /// Path to the `claude` CLI binary used for CLI-driven login.
    #[serde(default)]
    pub cli_path: Option<PathBuf>,
    /// Override path for Claude Code's `.credentials.json` file.
    #[serde(default)]
    pub credentials_path: Option<PathBuf>,
    /// Claude CLI version reported in the `user-agent` header on OAuth requests.
    ///
    /// `None` uses the built-in default, which can go stale as Claude Code
    /// evolves; set this to match your installed CLI.
    #[serde(default)]
    pub claude_cli_version: Option<String>,
    /// Whether [`crate::provider::AuthProvider::logout`] also runs `claude auth logout`.
    ///
    /// Defaults to `false`: as a library, scoville clears only its own in-memory
    /// credentials, never the user's global Claude Code CLI login. Opt in
    /// explicitly when the host application owns the CLI installation.
    #[serde(default)]
    pub logout_cli: bool,
}

redacted_debug!(AnthropicConfig {
    api_key = optional,
    base_url,
    default_model,
    api_version,
    auth_hint,
    cli_path,
    credentials_path,
    claude_cli_version,
    logout_cli,
});

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            base_url: "https://api.anthropic.com".to_owned(),
            default_model: "claude-sonnet-4-5".to_owned(),
            api_version: "2023-06-01".to_owned(),
            auth_hint: Some(
                "Set ANTHROPIC_API_KEY, or sign in with `claude auth login` / client.login(\"anthropic\", LoginOptions { interactive: true, .. })".to_owned(),
            ),
            cli_path: std::env::var_os("CLAUDE_CLI_PATH").map(PathBuf::from),
            credentials_path: None,
            claude_cli_version: None,
            logout_cli: false,
        }
    }
}

impl AnthropicConfig {
    /// Set the API key, overriding `ANTHROPIC_API_KEY`.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
    /// Point the provider at another Messages-compatible endpoint.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
    /// Set the model used when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }
    /// Override where the Claude CLI is found, bypassing `CLAUDE_CLI_PATH` and `PATH`.
    pub fn with_cli_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.cli_path = Some(path.into());
        self
    }
    /// Read credentials from this file instead of the default `~/.claude` location.
    pub fn with_credentials_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.credentials_path = Some(path.into());
        self
    }
    /// Record the Claude CLI version, skipping the probe that would discover it.
    pub fn with_claude_cli_version(mut self, version: impl Into<String>) -> Self {
        self.claude_cli_version = Some(version.into());
        self
    }
    /// Allow [`crate::provider::AuthProvider::logout`] to also sign out of the global Claude CLI.
    pub fn with_logout_cli(mut self, logout_cli: bool) -> Self {
        self.logout_cli = logout_cli;
        self
    }
}
