//! Ports (hexagon boundaries). Domain defines them; infrastructure implements them.

use crate::{
    auth::{AuthStatus, LoginAction, LoginOptions, ProviderInfo},
    chat::{ChatRequest, ChatResponse, ModelInfo},
    error::Result,
};
use async_trait::async_trait;

#[cfg(feature = "streaming")]
pub type EventStream = std::pin::Pin<
    Box<dyn futures_core::Stream<Item = Result<crate::chat::StreamEvent>> + Send + 'static>,
>;

/// The main inference port.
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
            metadata: std::collections::BTreeMap::new(),
        }
    }

    /// List models known/available for this provider.
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;

    /// Perform a non-streaming chat completion.
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;

    /// Optional streaming chat completion.
    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, _request: ChatRequest) -> Result<EventStream> {
        Err(crate::error::Error::Unsupported(format!(
            "provider '{}' does not support streaming",
            self.id()
        )))
    }
}

/// A provider that can report login/auth status and optionally help a harness
/// perform login.
#[async_trait]
pub trait AuthProvider: Send + Sync {
    async fn auth_status(&self) -> Result<AuthStatus>;

    /// Start or describe a login flow.
    async fn login(&self, _options: LoginOptions) -> Result<LoginAction>;

    /// Logout / clear local credentials if the provider stores them.
    async fn logout(&self) -> Result<()> {
        Err(crate::error::Error::Unsupported(
            "logout not supported by this provider".to_owned(),
        ))
    }
}
