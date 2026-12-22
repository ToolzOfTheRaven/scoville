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

/// Configuration for OpenRouter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenRouterConfig {
    pub api_key: Option<String>,
    /// Optional management key (for key management endpoints; not used for chat).
    pub management_key: Option<String>,
    pub base_url: String,
    pub default_model: Option<String>,
    /// Optional app attribution header.
    pub http_referer: Option<String>,
    /// Optional app attribution header.
    pub x_title: Option<String>,
    pub auth_hint: Option<String>,
}

impl Default for OpenRouterConfig {
    fn default() -> Self {
        Self {
            api_key: std::env::var("OPENROUTER_API_KEY").ok(),
            management_key: std::env::var("OPENROUTER_MANAGEMENT_KEY").ok(),
            base_url: "https://openrouter.ai/api/v1".to_owned(),
            default_model: None,
            http_referer: None,
            x_title: None,
            auth_hint: Some("Set OPENROUTER_API_KEY, or pass OpenRouterConfig::with_api_key(...). Create keys at https://openrouter.ai/keys".to_owned()),
        }
    }
}

impl OpenRouterConfig {
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
    pub fn with_management_key(mut self, key: impl Into<String>) -> Self {
        self.management_key = Some(key.into());
        self
    }
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }
    pub fn with_http_referer(mut self, value: impl Into<String>) -> Self {
        self.http_referer = Some(value.into());
        self
    }
    pub fn with_x_title(mut self, value: impl Into<String>) -> Self {
        self.x_title = Some(value.into());
        self
    }
}

/// OpenRouter provider.
///
/// Uses OpenRouter's OpenAI-compatible chat completions API and adds attribution headers.
#[derive(Debug, Clone)]
pub struct OpenRouterProvider {
    config: OpenRouterConfig,
    inner: OpenAiCompatibleProvider,
}

impl OpenRouterProvider {
    pub fn new(config: OpenRouterConfig) -> Result<Self> {
        let mut inner_cfg =
            OpenAiCompatibleConfig::new("openrouter", "OpenRouter", config.base_url.clone());
        inner_cfg.api_key = config.api_key.clone();
        inner_cfg.default_model = config.default_model.clone();
        inner_cfg.auth_hint = config.auth_hint.clone();
        if let Some(v) = &config.http_referer {
            inner_cfg
                .extra_headers
                .insert("HTTP-Referer".to_owned(), v.clone());
        }
        if let Some(v) = &config.x_title {
            inner_cfg
                .extra_headers
                .insert("X-Title".to_owned(), v.clone());
        }
        let inner = OpenAiCompatibleProvider::new(inner_cfg)?;
        Ok(Self { config, inner })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(OpenRouterConfig::default())
    }

    pub fn config(&self) -> &OpenRouterConfig {
        &self.config
    }
}

#[async_trait]
impl InferenceProvider for OpenRouterProvider {
    fn id(&self) -> &str {
        "openrouter"
    }
    fn display_name(&self) -> &str {
        "OpenRouter"
    }

    fn info(&self) -> ProviderInfo {
        let mut info = self.inner.info();
        info.id = "openrouter".to_owned();
        info.display_name = "OpenRouter".to_owned();
        info.requires_auth = true;
        info.capabilities
            .extend(["model_listing".into(), "openrouter".into()]);
        info
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        self.inner.list_models().await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if self.config.api_key.is_none() {
            return Err(Error::Auth(
                "missing OpenRouter API key (set OPENROUTER_API_KEY)".to_owned(),
            ));
        }
        let mut resp = self.inner.chat(request).await?;
        resp.provider = "openrouter".to_owned();
        Ok(resp)
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        if self.config.api_key.is_none() {
            return Err(Error::Auth(
                "missing OpenRouter API key (set OPENROUTER_API_KEY)".to_owned(),
            ));
        }
        let stream = self.inner.chat_stream(request).await?;
        Ok(Box::pin(stream.map(|event| {
            event.map(|event| match event {
                crate::types::StreamEvent::Done { mut response } => {
                    response.provider = "openrouter".to_owned();
                    crate::types::StreamEvent::Done { response }
                }
                other => other,
            })
        })))
    }
}

#[async_trait]
impl AuthProvider for OpenRouterProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let (state, message) = if self.config.api_key.is_some() {
            (
                AuthState::LoggedIn,
                Some("OPENROUTER_API_KEY is configured".to_owned()),
            )
        } else {
            (
                AuthState::LoggedOut,
                Some("OPENROUTER_API_KEY is not set".to_owned()),
            )
        };
        let mut details = BTreeMap::new();
        details.insert(
            "management_key_configured".to_owned(),
            serde_json::json!(self.config.management_key.is_some()),
        );
        Ok(AuthStatus {
            provider: "openrouter".to_owned(),
            state,
            user: None,
            message,
            details,
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        Ok(LoginAction::Instruction {
            message: "Create an API key at https://openrouter.ai/keys and set OPENROUTER_API_KEY. Optional: set OPENROUTER_MANAGEMENT_KEY for management endpoints.".to_owned(),
        })
    }
}
