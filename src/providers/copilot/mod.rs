//! GitHub Copilot provider.
//!
//! Split by concern rather than by size: `config` holds the connection mode and
//! settings, `credentials` discovers GitHub tokens and exchanges them for
//! Copilot sessions, `wire` carries the headers and request shaping GitHub
//! demands, and `auth` answers "am I signed in" and drives the login flows.
//! What is left here is the provider itself: construction and the
//! [`InferenceProvider`] implementation.

mod auth;
mod config;
mod credentials;
mod device_flow;
mod wire;

pub use config::{CopilotConfig, CopilotMode};

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
#[cfg(feature = "streaming")]
use futures_util::StreamExt;

use crate::cli_auth::{CliCredential, find_executable};
use crate::error::{Error, Result};
use crate::provider::{InferenceProvider, ProviderInfo};
use crate::types::{ChatRequest, ChatResponse, ModelInfo, rebrand_response};
use config::DEFAULT_COPILOT_MODEL;
use credentials::copilot_credential;
use wire::{COPILOT_EDITOR_HEADERS, has_image_content, infer_initiator};

use crate::providers::openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider};

/// GitHub Copilot provider.
///
/// By default ([`CopilotMode::Cli`]) it imports credentials from the GitHub
/// Copilot CLI (`copilot login`, `~/.copilot/config.json`, OS keychain, `gh auth token`)
/// and exchanges them for Copilot API tokens automatically. Proxy and external
/// SDK adapter modes are also supported.
#[derive(Debug, Clone)]
pub struct CopilotProvider {
    config: CopilotConfig,
    /// The proxy provider, built only in [`CopilotMode::OpenAiCompatible`].
    inner: Option<OpenAiCompatibleProvider>,
    http: reqwest::Client,
    runtime: Arc<RwLock<credentials::CopilotRuntime>>,
    /// Last background login failure, surfaced by `auth_status` instead of
    /// vanishing into the spawned task.
    login_error: Arc<RwLock<Option<String>>>,
}

impl CopilotProvider {
    /// Build the provider, standing up the inner proxy provider only in
    /// [`CopilotMode::OpenAiCompatible`]. Fails if the HTTP client or that inner
    /// provider cannot be constructed.
    pub fn new(config: CopilotConfig) -> Result<Self> {
        let http = crate::providers::http::http_client(None)?;
        let inner = match &config.mode {
            CopilotMode::OpenAiCompatible(cfg) => Some(OpenAiCompatibleProvider::new(cfg.clone())?),
            CopilotMode::Cli | CopilotMode::External => None,
        };
        Ok(Self {
            config,
            inner,
            http,
            runtime: Arc::new(RwLock::new(credentials::CopilotRuntime::default())),
            login_error: Arc::new(RwLock::new(None)),
        })
    }

    /// Build from the environment, using CLI-discovery defaults.
    pub fn from_env() -> Result<Self> {
        Self::new(CopilotConfig::default())
    }

    /// The config this provider was built from.
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    /// Locate the Copilot CLI, honouring an explicit path override.
    pub(super) fn copilot_binary(&self) -> Option<PathBuf> {
        find_executable(
            self.config.cli_path.clone(),
            Some("COPILOT_CLI_PATH"),
            &["copilot"],
        )
    }

    pub(super) fn cli_available(&self) -> bool {
        self.copilot_binary().is_some()
    }

    pub(super) fn last_login_error(&self) -> Option<String> {
        self.login_error.read().ok().and_then(|guard| guard.clone())
    }

    pub(super) fn clear_login_error(&self) {
        if let Ok(mut guard) = self.login_error.write() {
            *guard = None;
        }
    }

    /// The model to use when a request names none.
    pub(super) fn default_model(&self) -> String {
        self.config
            .default_model
            .clone()
            .unwrap_or_else(|| DEFAULT_COPILOT_MODEL.to_owned())
    }

    fn external_error() -> Error {
        Error::Unsupported(
            "CopilotProvider is configured as External. Use CopilotConfig::default() for CLI-driven login, CopilotConfig::openai_compatible(...) for a proxy endpoint, or implement InferenceProvider using the `copilot-sdk` crate for native JSON-RPC Copilot sessions.".to_owned(),
        )
    }

    /// Build the OpenAI-compatible config for an exchanged Copilot credential,
    /// shared by `list_models`, `chat` and `chat_stream`.
    fn copilot_http_config(
        &self,
        token: &CliCredential,
        request: Option<&ChatRequest>,
    ) -> OpenAiCompatibleConfig {
        let base_url = token
            .endpoint
            .clone()
            .unwrap_or_else(|| self.config.copilot_api_url.clone());
        let mut cfg = OpenAiCompatibleConfig::new("copilot", "GitHub Copilot", base_url)
            .with_api_key(token.token.clone())
            .with_default_model(self.default_model())
            .with_auth_hint("Authenticated via GitHub Copilot CLI credentials");
        for (name, value) in COPILOT_EDITOR_HEADERS {
            cfg = cfg.with_header(name, value);
        }
        if let Some(request) = request {
            cfg = cfg
                .with_header("Openai-Intent", "conversation-edits")
                .with_header("X-Initiator", infer_initiator(&request.messages));
            if has_image_content(&request.messages) {
                cfg = cfg.with_header("Copilot-Vision-Request", "true");
            }
        }
        cfg
    }

    /// Build an OpenAI-compatible provider backed by exchanged Copilot credentials.
    async fn cli_http_provider(&self, request: &ChatRequest) -> Result<OpenAiCompatibleProvider> {
        let token = copilot_credential(self).await?;
        OpenAiCompatibleProvider::new(self.copilot_http_config(&token, Some(request)))
    }
}

#[async_trait]
impl InferenceProvider for CopilotProvider {
    fn id(&self) -> &str {
        "copilot"
    }
    fn display_name(&self) -> &str {
        "GitHub Copilot"
    }

    fn info(&self) -> ProviderInfo {
        let mut capabilities = vec!["chat".into(), "copilot".into()];
        match &self.config.mode {
            CopilotMode::Cli => {
                capabilities.push("cli_login".into());
                capabilities.push("cli_token_exchange".into());
                capabilities.push("device_flow".into());
            }
            CopilotMode::OpenAiCompatible(_) => capabilities.push("openai_compatible_proxy".into()),
            CopilotMode::External => capabilities.push("external_sdk_required".into()),
        }
        ProviderInfo {
            id: "copilot".to_owned(),
            display_name: "GitHub Copilot".to_owned(),
            capabilities,
            requires_auth: true,
            auth_hint: self.config.auth_hint.clone(),
            base_url: match &self.config.mode {
                CopilotMode::Cli => Some(self.config.copilot_api_url.clone()),
                CopilotMode::OpenAiCompatible(cfg) => Some(cfg.base_url.clone()),
                CopilotMode::External => None,
            },
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        if let Some(inner) = &self.inner {
            return inner.list_models().await;
        }
        match &self.config.mode {
            CopilotMode::Cli => {
                let token = copilot_credential(self).await?;
                let cfg = self.copilot_http_config(&token, None);
                OpenAiCompatibleProvider::new(cfg)?.list_models().await
            }
            CopilotMode::OpenAiCompatible(_) | CopilotMode::External => Ok(Vec::new()),
        }
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if let Some(inner) = &self.inner {
            let mut resp = inner.chat(request).await?;
            rebrand_response(&mut resp, "copilot");
            return Ok(resp);
        }
        match &self.config.mode {
            CopilotMode::Cli => {
                let mut resp = self
                    .cli_http_provider(&request)
                    .await?
                    .chat(request)
                    .await?;
                rebrand_response(&mut resp, "copilot");
                Ok(resp)
            }
            CopilotMode::OpenAiCompatible(_) | CopilotMode::External => Err(Self::external_error()),
        }
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        let inner = if let Some(inner) = &self.inner {
            inner.clone()
        } else if matches!(self.config.mode, CopilotMode::Cli) {
            self.cli_http_provider(&request).await?
        } else {
            return Err(Self::external_error());
        };
        let stream = inner.chat_stream(request).await?;
        Ok(Box::pin(stream.map(|event| {
            event.map(|mut event| {
                crate::types::rebrand_event(&mut event, "copilot");
                event
            })
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_mode_is_the_default_and_reports_cli_capabilities() {
        let provider = CopilotProvider::new(CopilotConfig::default()).expect("provider");
        assert!(matches!(provider.config().mode, CopilotMode::Cli));
        let info = provider.info();
        assert!(info.capabilities.iter().any(|c| c == "cli_login"));
        assert!(info.capabilities.iter().any(|c| c == "cli_token_exchange"));
        assert_eq!(
            info.base_url.as_deref(),
            Some(config::DEFAULT_COPILOT_API_URL)
        );
    }

    #[test]
    fn external_mode_still_reports_sdk_requirement() {
        let provider = CopilotProvider::new(CopilotConfig::external()).expect("provider");
        let info = provider.info();
        assert!(
            info.capabilities
                .iter()
                .any(|c| c == "external_sdk_required")
        );
        assert!(info.base_url.is_none());
    }
}
