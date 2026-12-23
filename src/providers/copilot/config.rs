//! Copilot connection modes and settings.
//!
//! Copilot can be reached three ways: by importing credentials from the GitHub
//! Copilot CLI, through an OpenAI-compatible proxy, or by handing session
//! management to an external SDK. This module owns that choice together with the
//! endpoint and model defaults that travel with it.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::providers::openai_compatible::OpenAiCompatibleConfig;

/// Default GitHub API base used for the Copilot token exchange.
pub(super) const DEFAULT_GITHUB_API_URL: &str = "https://api.github.com";
/// Default Copilot OpenAI-compatible API base.
pub(super) const DEFAULT_COPILOT_API_URL: &str = "https://api.githubcopilot.com";
/// Default model used when CLI credentials are imported and no model is specified.
pub(super) const DEFAULT_COPILOT_MODEL: &str = "gpt-4o";

/// Hint shown when CLI mode is configured but nothing has been imported yet.
const CLI_LOGIN_HINT: &str = "Run `copilot login` (or call client.login(\"copilot\", LoginOptions { interactive: true, .. })) to import GitHub Copilot CLI credentials. Alternatively configure an OpenAI-compatible proxy with CopilotConfig::openai_compatible(...).";

/// How to connect to GitHub Copilot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CopilotMode {
    /// Authenticate via the GitHub Copilot CLI (`copilot login`) and call
    /// Copilot's OpenAI-compatible HTTP API using exchanged session tokens.
    Cli,
    /// Use an OpenAI-compatible endpoint that fronts Copilot.
    OpenAiCompatible(OpenAiCompatibleConfig),
    /// Copilot is managed externally by a dedicated SDK/runtime.
    External,
}

/// Configuration for Copilot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopilotConfig {
    pub mode: CopilotMode,
    /// Path to Copilot CLI binary (used for status/login).
    pub cli_path: Option<PathBuf>,
    /// Optional default model.
    pub default_model: Option<String>,
    pub auth_hint: Option<String>,
    /// GitHub API base for the Copilot token exchange (override for GitHub Enterprise/tests).
    #[serde(default = "default_github_api_url")]
    pub github_api_url: String,
    /// Copilot API base for chat completions (override for GitHub Enterprise/tests).
    #[serde(default = "default_copilot_api_url")]
    pub copilot_api_url: String,
}

fn default_github_api_url() -> String {
    DEFAULT_GITHUB_API_URL.to_owned()
}

fn default_copilot_api_url() -> String {
    DEFAULT_COPILOT_API_URL.to_owned()
}

impl Default for CopilotConfig {
    fn default() -> Self {
        Self::from_mode(CopilotMode::Cli, CLI_LOGIN_HINT)
    }
}

impl CopilotConfig {
    /// Assemble a config for `mode`, filling in the fields every mode shares.
    ///
    /// The CLI path comes from the environment in all three modes: even proxy and
    /// external configs report CLI availability in their auth diagnostics.
    fn from_mode(mode: CopilotMode, auth_hint: &str) -> Self {
        Self {
            mode,
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some(auth_hint.to_owned()),
            github_api_url: default_github_api_url(),
            copilot_api_url: default_copilot_api_url(),
        }
    }

    /// Use an OpenAI-compatible proxy endpoint for Copilot.
    pub fn openai_compatible(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let mut cfg = OpenAiCompatibleConfig::new("copilot", "GitHub Copilot", base_url);
        cfg.api_key = api_key;
        cfg.auth_hint = Some("Configure the Copilot proxy endpoint and credentials.".to_owned());
        Self::from_mode(
            CopilotMode::OpenAiCompatible(cfg),
            "Using OpenAI-compatible Copilot proxy.",
        )
    }

    /// Defer Copilot session management to an external SDK/adapter.
    ///
    /// Use this when your harness owns the Copilot lifecycle via `copilot-sdk`
    /// and registers a `CopilotSessionAdapter` with the client. The trait lives
    /// behind the `copilot` feature, so it is not linked from here.
    pub fn external() -> Self {
        Self::from_mode(
            CopilotMode::External,
            "Implement CopilotSessionAdapter and call register_copilot_adapter(...), or use CopilotConfig::default() for CLI-driven login.",
        )
    }

    /// Set the model used when a request names none.
    ///
    /// In [`CopilotMode::OpenAiCompatible`] this is also pushed into the inner
    /// proxy config, so the two cannot drift apart.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        if let CopilotMode::OpenAiCompatible(cfg) = &mut self.mode {
            cfg.default_model = self.default_model.clone();
        }
        self
    }

    /// Override where the Copilot CLI is found, bypassing `PATH`.
    pub fn with_cli_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.cli_path = Some(path.into());
        self
    }

    /// Override GitHub/Copilot API endpoints (useful for GitHub Enterprise or tests).
    pub fn with_endpoints(
        mut self,
        github_api_url: impl Into<String>,
        copilot_api_url: impl Into<String>,
    ) -> Self {
        self.github_api_url = github_api_url.into();
        self.copilot_api_url = copilot_api_url.into();
        self
    }
}
