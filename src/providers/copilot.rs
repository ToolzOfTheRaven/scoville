use crate::{
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    providers::openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, ChatResponse, ModelInfo},
};
use async_trait::async_trait;
#[cfg(feature = "streaming")]
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// How to connect to GitHub Copilot.
///
/// GitHub Copilot's native agent runtime uses a JSON-RPC protocol (stdio/TCP)
/// rather than a plain HTTP chat-completions API. There are Rust SDKs for that
/// protocol (e.g. `copilot-sdk` on crates.io / Microsoft's `copilot-sdk`).
///
/// To keep this crate lightweight and dependency-stable, `CopilotProvider`
/// supports two integration modes:
///
/// 1. **OpenAI-compatible proxy** (`CopilotMode::OpenAiCompatible`): point to a
///    local/remote endpoint that exposes Copilot through an OpenAI-compatible API.
///    This is the easiest drop-in mode for harnesses that already proxy Copilot.
/// 2. **External** (`CopilotMode::External`): use this as a placeholder/config
///    carrier when your harness owns the Copilot session lifecycle via a dedicated
///    Copilot SDK. You can implement [`InferenceProvider`] for your own adapter
///    and register it in [`crate::Client`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CopilotMode {
    /// Use an OpenAI-compatible endpoint that fronts Copilot.
    OpenAiCompatible(OpenAiCompatibleConfig),
    /// Copilot is managed externally by a dedicated SDK/runtime.
    External,
}

/// Configuration for Copilot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopilotConfig {
    pub mode: CopilotMode,
    /// Path to Copilot CLI binary (used for status/login hints).
    pub cli_path: Option<PathBuf>,
    /// Optional default model.
    pub default_model: Option<String>,
    pub auth_hint: Option<String>,
}

impl Default for CopilotConfig {
    fn default() -> Self {
        Self {
            mode: CopilotMode::External,
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some(
                "Install/authenticate GitHub Copilot CLI (`copilot` in PATH), or configure an OpenAI-compatible Copilot proxy with CopilotConfig::openai_compatible(...). For native JSON-RPC integration, use the `copilot-sdk` crate and wrap it as an InferenceProvider.".to_owned(),
            ),
        }
    }
}

impl CopilotConfig {
    /// Use an OpenAI-compatible proxy endpoint for Copilot.
    pub fn openai_compatible(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let mut cfg = OpenAiCompatibleConfig::new("copilot", "GitHub Copilot", base_url);
        cfg.api_key = api_key;
        cfg.auth_hint = Some("Configure the Copilot proxy endpoint and credentials.".to_owned());
        Self {
            mode: CopilotMode::OpenAiCompatible(cfg),
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some("Using OpenAI-compatible Copilot proxy.".to_owned()),
        }
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        if let CopilotMode::OpenAiCompatible(cfg) = &mut self.mode {
            cfg.default_model = self.default_model.clone();
        }
        self
    }

    pub fn with_cli_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.cli_path = Some(path.into());
        self
    }
}

/// GitHub Copilot provider.
#[derive(Debug, Clone)]
pub struct CopilotProvider {
    config: CopilotConfig,
    inner: Option<OpenAiCompatibleProvider>,
}

impl CopilotProvider {
    pub fn new(config: CopilotConfig) -> Result<Self> {
        let inner = match &config.mode {
            CopilotMode::OpenAiCompatible(cfg) => Some(OpenAiCompatibleProvider::new(cfg.clone())?),
            CopilotMode::External => None,
        };
        Ok(Self { config, inner })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(CopilotConfig::default())
    }

    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    fn external_error() -> Error {
        Error::Unsupported(
            "CopilotProvider is configured as External. Use CopilotConfig::openai_compatible(...) for a proxy endpoint, or implement InferenceProvider using the `copilot-sdk` crate for native JSON-RPC Copilot sessions.".to_owned(),
        )
    }

    #[cfg(feature = "copilot")]
    fn cli_available(&self) -> bool {
        crate::providers::copilot_native::detect_copilot_cli(self.config.cli_path.clone()).is_some()
    }

    #[cfg(not(feature = "copilot"))]
    fn cli_available(&self) -> bool {
        let bin = self
            .config
            .cli_path
            .clone()
            .or_else(|| Some(PathBuf::from("copilot")));
        let Some(bin) = bin else {
            return false;
        };
        // Best-effort: check PATH/absolute existence.
        if bin.components().count() > 1 {
            return bin.exists();
        }
        std::env::var_os("PATH")
            .map(|paths| std::env::split_paths(&paths).any(|p| p.join(&bin).exists()))
            .unwrap_or(false)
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
        if self.inner.is_some() {
            capabilities.push("openai_compatible_proxy".into());
        } else {
            capabilities.push("external_sdk_required".into());
        }
        ProviderInfo {
            id: "copilot".to_owned(),
            display_name: "GitHub Copilot".to_owned(),
            capabilities,
            requires_auth: true,
            auth_hint: self.config.auth_hint.clone(),
            base_url: match &self.config.mode {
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
        // No native protocol client bundled; return empty list with the expectation
        // that the harness supplies models (Copilot SDKs expose model listing).
        Ok(Vec::new())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if let Some(inner) = &self.inner {
            let mut resp = inner.chat(request).await?;
            resp.provider = "copilot".to_owned();
            return Ok(resp);
        }
        Err(Self::external_error())
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        let Some(inner) = &self.inner else {
            return Err(Self::external_error());
        };
        let stream = inner.chat_stream(request).await?;
        Ok(Box::pin(stream.map(|event| {
            event.map(|event| match event {
                crate::types::StreamEvent::Done { mut response } => {
                    response.provider = "copilot".to_owned();
                    crate::types::StreamEvent::Done { response }
                }
                other => other,
            })
        })))
    }
}

#[async_trait]
impl AuthProvider for CopilotProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let cli_available = self.cli_available();
        let mut details = BTreeMap::new();
        details.insert("cli_available".to_owned(), serde_json::json!(cli_available));
        details.insert(
            "mode".to_owned(),
            serde_json::json!(match self.config.mode {
                CopilotMode::OpenAiCompatible(_) => "openai_compatible_proxy",
                CopilotMode::External => "external",
            }),
        );
        #[cfg(feature = "copilot")]
        {
            let cli =
                crate::providers::copilot_native::copilot_cli_version(self.config.cli_path.clone())
                    .await;
            details.insert("cli_version".to_owned(), serde_json::json!(cli.version));
            details.insert(
                "native_adapter_available".to_owned(),
                serde_json::json!(true),
            );
        }

        let (state, message) = match &self.config.mode {
            CopilotMode::OpenAiCompatible(cfg) => {
                if cfg.api_key.is_some() {
                    (
                        AuthState::LoggedIn,
                        Some("Copilot proxy API key is configured".to_owned()),
                    )
                } else {
                    (
                        AuthState::Unknown,
                        Some("Copilot proxy configured but no API key set".to_owned()),
                    )
                }
            }
            CopilotMode::External => {
                if cli_available {
                    (AuthState::Unknown, Some("Copilot CLI found. Native auth/session status requires the `copilot-sdk` runtime integration.".to_owned()))
                } else {
                    (
                        AuthState::LoggedOut,
                        Some("Copilot CLI not found in PATH and no proxy configured.".to_owned()),
                    )
                }
            }
        };

        Ok(AuthStatus {
            provider: "copilot".to_owned(),
            state,
            user: None,
            message,
            details,
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        match &self.config.mode {
            CopilotMode::OpenAiCompatible(_) => Ok(LoginAction::Instruction {
                message: "Configure your Copilot proxy credentials, or use the GitHub Copilot CLI/SDK login flow for native mode.".to_owned(),
            }),
            CopilotMode::External => Ok(LoginAction::Instruction {
                message: if cfg!(feature = "copilot") {
                    "For native Copilot: install GitHub Copilot CLI, ensure `copilot` is in PATH (or set COPILOT_CLI_PATH), then authenticate via `copilot auth` or your copilot-sdk session. Implement CopilotSessionAdapter and call register_copilot_adapter(...) to wire a native SDK. For a drop-in HTTP proxy, configure CopilotConfig::openai_compatible(base_url, api_key).".to_owned()
                } else {
                    "For native Copilot: install GitHub Copilot CLI, ensure `copilot` is in PATH (or set COPILOT_CLI_PATH), then authenticate via the Copilot CLI/SDK flow. For a harness-friendly drop-in, configure CopilotConfig::openai_compatible(base_url, api_key).".to_owned()
                },
            }),
        }
    }
}
