//! OpenRouter: an OpenAI-compatible endpoint with attribution headers.
//!
//! A thin wrapper rather than a dialect of its own — it translates its config
//! into an [`OpenAiCompatibleProvider`], adds the `HTTP-Referer` and `X-Title`
//! headers OpenRouter ranks apps by, and rebrands responses so a harness sees
//! `openrouter` rather than the inner provider id.

use crate::redact::redacted_debug;
#[cfg(feature = "streaming")]
use crate::types::rebrand_event;
use crate::{
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    providers::openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, ChatResponse, ModelInfo, rebrand_response},
};
use async_trait::async_trait;
#[cfg(feature = "streaming")]
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Configuration for OpenRouter.
#[derive(Clone, Serialize, Deserialize)]
pub struct OpenRouterConfig {
    /// Chat credential. Never serialized, so a saved config comes back without it.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Optional management key (for key management endpoints; not used for chat).
    /// Never serialized, for the same reason as `api_key`.
    #[serde(skip_serializing)]
    pub management_key: Option<String>,
    /// Chat completions endpoint.
    pub base_url: String,
    /// Model used when a request names none.
    pub default_model: Option<String>,
    /// Optional app attribution header.
    pub http_referer: Option<String>,
    /// Optional app attribution header.
    pub x_title: Option<String>,
    pub auth_hint: Option<String>,
}

redacted_debug!(OpenRouterConfig {
    api_key = optional,
    management_key = optional,
    base_url,
    default_model,
    http_referer,
    x_title,
    auth_hint,
});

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
    /// Set the chat credential, overriding `OPENROUTER_API_KEY`.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
    /// Set the management key, overriding `OPENROUTER_MANAGEMENT_KEY`.
    pub fn with_management_key(mut self, key: impl Into<String>) -> Self {
        self.management_key = Some(key.into());
        self
    }
    /// Point the provider at another OpenAI-compatible endpoint.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
    /// Set the model used when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }
    /// Set the `HTTP-Referer` attribution header.
    pub fn with_http_referer(mut self, value: impl Into<String>) -> Self {
        self.http_referer = Some(value.into());
        self
    }
    /// Set the `X-Title` attribution header.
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
    /// Build the provider, translating the config into its OpenAI-compatible
    /// inner provider plus the attribution headers. Fails on an unusable `base_url`.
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

    /// Build from the environment: `OPENROUTER_API_KEY` and
    /// `OPENROUTER_MANAGEMENT_KEY`, with OpenRouter's default endpoint.
    pub fn from_env() -> Result<Self> {
        Self::new(OpenRouterConfig::default())
    }

    /// The config this provider was built from.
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
        rebrand_response(&mut resp, "openrouter");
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
            event.map(|mut event| {
                rebrand_event(&mut event, "openrouter");
                event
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Message;

    #[test]
    fn openrouter_config_never_prints_or_serializes_secrets() {
        let cfg = OpenRouterConfig::default()
            .with_api_key("or-secret-key")
            .with_management_key("or-secret-management");
        let debug = format!("{cfg:?}");
        let json = serde_json::to_string(&cfg).expect("serialize");
        for text in [&debug, &json] {
            assert!(!text.contains("or-secret-key"), " leaked: {text}");
            assert!(!text.contains("or-secret-management"), " leaked: {text}");
        }
        assert!(debug.contains("<redacted>"), "redaction visible: {debug}");
        let value: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert!(
            value.get("api_key").is_none(),
            "secret field serialized: {json}"
        );
        assert!(
            value.get("management_key").is_none(),
            "secret field serialized: {json}"
        );
    }

    #[test]
    fn openrouter_provider_forwards_attribution_and_settings() {
        let provider = OpenRouterProvider::new(
            OpenRouterConfig::default()
                .with_api_key("or-key")
                .with_management_key("or-manage")
                .with_base_url("https://router.test/api/v1")
                .with_default_model("openai/gpt-test")
                .with_http_referer("https://app.test")
                .with_x_title("Harness"),
        )
        .expect("provider");
        let inner = provider.inner.config();
        assert_eq!(inner.api_key.as_deref(), Some("or-key"));
        assert_eq!(inner.base_url, "https://router.test/api/v1");
        assert_eq!(inner.default_model.as_deref(), Some("openai/gpt-test"));
        assert_eq!(
            inner.extra_headers.get("HTTP-Referer").map(String::as_str),
            Some("https://app.test")
        );
        assert_eq!(
            inner.extra_headers.get("X-Title").map(String::as_str),
            Some("Harness")
        );

        let info = provider.info();
        assert!(info.requires_auth);
        assert!(info.capabilities.iter().any(|c| c == "model_listing"));
        assert_eq!(info.base_url.as_deref(), Some("https://router.test/api/v1"));
    }

    fn without_api_key() -> OpenRouterConfig {
        OpenRouterConfig {
            api_key: None,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn openrouter_auth_status_and_login_report_key_state() {
        let missing = OpenRouterProvider::new(without_api_key().with_management_key("or-manage"))
            .expect("provider");
        let status = missing.auth_status().await.expect("status");
        assert_eq!(status.state, AuthState::LoggedOut);
        assert_eq!(
            status
                .details
                .get("management_key_configured")
                .and_then(|v| v.as_bool()),
            Some(true)
        );
        assert!(matches!(
            missing.login(LoginOptions::default()).await.expect("login"),
            LoginAction::Instruction { message } if message.contains("OPENROUTER_API_KEY")
        ));

        let ready = OpenRouterProvider::new(OpenRouterConfig::default().with_api_key("or-key"))
            .expect("provider");
        assert_eq!(
            ready.auth_status().await.expect("status").state,
            AuthState::LoggedIn
        );
    }

    #[tokio::test]
    async fn openrouter_chat_requires_an_api_key() {
        let provider = OpenRouterProvider::new(without_api_key()).expect("provider");
        let err = provider
            .chat(ChatRequest::new(vec![Message::user("hi")]))
            .await
            .expect_err("no key must be rejected locally");
        assert!(
            matches!(err, Error::Auth(_)),
            "expected an Auth error, got {err:?}"
        );
        assert!(err.to_string().contains("OPENROUTER_API_KEY"));
    }

    #[cfg(feature = "streaming")]
    #[tokio::test]
    async fn openrouter_stream_requires_an_api_key() {
        let provider = OpenRouterProvider::new(without_api_key()).expect("provider");
        let err = match provider
            .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
            .await
        {
            Ok(_) => panic!("no key must be rejected locally"),
            Err(err) => err,
        };
        assert!(
            matches!(err, Error::Auth(_)),
            "expected an Auth error, got {err:?}"
        );
    }
}
