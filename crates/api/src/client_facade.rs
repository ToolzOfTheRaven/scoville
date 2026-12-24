use scoville_application::client::HarnessSnapshot as InnerSnapshot;
use scoville_domain::{
    auth::{AuthStatus, LoginAction, LoginOptions, ProviderInfo},
    chat::{ChatRequest, ChatResponse, ModelInfo},
    cost::{CostGap, ModelPricing, UsageCost},
    error::Result,
    port::{AuthProvider, InferenceProvider},
};
use std::sync::Arc;

pub use scoville_application::client::HarnessSnapshot;

/// A registry/client that holds multiple inference providers.
///
/// Facade over the application-layer [`scoville_application::Client`], with
/// infrastructure convenience constructors.
#[derive(Default)]
pub struct Client(scoville_application::Client);

impl Client {
    /// Create an empty client.
    pub fn new() -> Self {
        Self(scoville_application::Client::new())
    }

    /// Register an inference provider.
    pub fn register_provider<P>(&mut self, provider: P) -> &mut Self
    where
        P: InferenceProvider + 'static,
    {
        self.0.register_provider(provider);
        self
    }

    /// Register a provider that also implements [`AuthProvider`].
    pub fn register_auth_provider<P>(&mut self, provider: P) -> &mut Self
    where
        P: InferenceProvider + AuthProvider + 'static,
    {
        self.0.register_auth_provider(provider);
        self
    }

    /// Register a price list for one (provider, model) pair.
    pub fn register_pricing(
        &mut self,
        provider: impl Into<String>,
        model: impl Into<String>,
        pricing: ModelPricing,
    ) -> &mut Self {
        self.0.register_pricing(provider, model, pricing);
        self
    }

    /// Register a local inference server from a [`crate::providers::LocalProfile`].
    #[cfg(feature = "local")]
    pub fn register_local(
        &mut self,
        profile: scoville_infrastructure::providers::LocalProfile,
    ) -> Result<&mut Self> {
        let provider = profile.into_provider()?;
        self.0.register_provider(provider);
        Ok(self)
    }

    /// Set the default provider id.
    pub fn set_default_provider(&mut self, id: impl Into<String>) -> Result<&mut Self> {
        self.0.set_default_provider(id)?;
        Ok(self)
    }

    /// Get the default provider id.
    pub fn default_provider(&self) -> Option<&str> {
        self.0.default_provider()
    }

    /// List registered provider ids.
    pub fn provider_ids(&self) -> Vec<String> {
        self.0.provider_ids()
    }

    /// Get a provider by id.
    pub fn provider(&self, id: &str) -> Result<Arc<dyn InferenceProvider>> {
        self.0.provider(id)
    }

    /// Get a provider by id or the default provider.
    pub fn provider_or_default(&self, id: Option<&str>) -> Result<Arc<dyn InferenceProvider>> {
        self.0.provider_or_default(id)
    }

    /// Provider metadata for UIs.
    pub fn provider_infos(&self) -> Vec<ProviderInfo> {
        self.0.provider_infos()
    }

    /// List models for a provider (or default).
    pub async fn list_models(&self, provider: Option<&str>) -> Result<Vec<ModelInfo>> {
        self.0.list_models(provider).await
    }

    /// List models from all providers. Errors are returned per-provider.
    pub async fn list_all_models(&self) -> Vec<(String, Result<Vec<ModelInfo>>)> {
        self.0.list_all_models().await
    }

    /// Send a chat request to a provider (or default).
    pub async fn chat(&self, provider: Option<&str>, request: ChatRequest) -> Result<ChatResponse> {
        self.0.chat(provider, request).await
    }

    /// Stream a chat request to a provider (or default) as unified stream events.
    #[cfg(feature = "streaming")]
    pub async fn chat_stream(
        &self,
        provider: Option<&str>,
        request: ChatRequest,
    ) -> Result<scoville_domain::port::EventStream> {
        self.0.chat_stream(provider, request).await
    }

    /// Estimated cost of a chat response in USD, if pricing is registered.
    pub fn estimate_cost(&self, response: &ChatResponse) -> Option<UsageCost> {
        self.0.estimate_cost(response)
    }

    /// Why [`Self::estimate_cost`] returned `None`, or `None` when it did not.
    pub fn cost_gap(&self, response: &ChatResponse) -> Option<CostGap> {
        self.0.cost_gap(response)
    }

    /// Resolve the registered pricing for a (provider, model) pair.
    pub fn resolve_pricing(&self, provider: &str, model: &str) -> Option<ModelPricing> {
        self.0.resolve_pricing(provider, model)
    }

    /// Query auth status for a provider that supports it.
    pub async fn auth_status(&self, provider: &str) -> Result<AuthStatus> {
        self.0.auth_status(provider).await
    }

    /// Get login action/instructions for a provider that supports it.
    pub async fn login(&self, provider: &str, options: LoginOptions) -> Result<LoginAction> {
        self.0.login(provider, options).await
    }

    /// Logout from a provider that supports it.
    pub async fn logout(&self, provider: &str) -> Result<()> {
        self.0.logout(provider).await
    }

    /// Convenience: return a compact "harness info" snapshot.
    pub async fn harness_snapshot(&self) -> HarnessSnapshot {
        let inner: InnerSnapshot = self.0.harness_snapshot().await;
        inner
    }
}
