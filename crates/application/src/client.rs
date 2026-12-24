//! [`Client`]: the registry a harness holds one of.
//!
//! The client owns the registered providers and their credentials, and is the
//! entry point for sending a [`ChatRequest`] without naming a backend. It also
//! answers what a registry can: which models exist, who is signed in, and what
//! a call cost — [`Client::estimate_cost`] resolves provider and model from the
//! response itself, so cost tracking does not depend on the caller wiring it up.
//!
//! Providers are held as `Arc<dyn InferenceProvider>`, so a backend a harness
//! wrote itself sits alongside the built-ins with no special case.

use scoville_domain::{
    auth::{AuthStatus, LoginAction, LoginOptions, ProviderInfo},
    chat::{ChatRequest, ChatResponse, ModelInfo},
    cost::{CostGap, ModelPricing, UsageCost, calculate_cost},
    error::{Error, Result},
    port::{AuthProvider, InferenceProvider},
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A registry/client that holds multiple inference providers.
///
/// This is the main "easy to plug into a harness" entry point.
#[derive(Default)]
pub struct Client {
    providers: BTreeMap<String, Arc<dyn InferenceProvider>>,
    auth: BTreeMap<String, Arc<dyn AuthProvider>>,
    /// provider id -> model id -> price list, for [`Client::estimate_cost`].
    pricing: BTreeMap<String, BTreeMap<String, ModelPricing>>,
    default_provider: Option<String>,
}

impl Client {
    /// Create an empty client.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an inference provider.
    pub fn register_provider<P>(&mut self, provider: P) -> &mut Self
    where
        P: InferenceProvider + 'static,
    {
        let id = provider.id().to_owned();
        if self.default_provider.is_none() {
            self.default_provider = Some(id.clone());
        }
        self.providers.insert(id, Arc::new(provider));
        self
    }

    /// Register a provider that also implements [`AuthProvider`].
    pub fn register_auth_provider<P>(&mut self, provider: P) -> &mut Self
    where
        P: InferenceProvider + AuthProvider + 'static,
    {
        let id = provider.id().to_owned();
        if self.default_provider.is_none() {
            self.default_provider = Some(id.clone());
        }
        let arc = Arc::new(provider);
        self.providers
            .insert(id.clone(), arc.clone() as Arc<dyn InferenceProvider>);
        self.auth.insert(id, arc as Arc<dyn AuthProvider>);
        self
    }

    /// Register a price list for one (provider, model) pair.
    ///
    /// Local servers have no per-token price to report, so this is how a harness
    /// pins a negotiated rate or prices a proxy in electricity cost. Pairs
    /// nobody registered honestly yield `None` from [`Self::estimate_cost`].
    pub fn register_pricing(
        &mut self,
        provider: impl Into<String>,
        model: impl Into<String>,
        pricing: ModelPricing,
    ) -> &mut Self {
        self.pricing
            .entry(provider.into())
            .or_default()
            .insert(model.into(), pricing);
        self
    }

    /// Set the default provider id.
    pub fn set_default_provider(&mut self, id: impl Into<String>) -> Result<&mut Self> {
        let id = id.into();
        if !self.providers.contains_key(&id) {
            return Err(Error::ProviderNotFound(id));
        }
        self.default_provider = Some(id);
        Ok(self)
    }

    /// Get the default provider id.
    pub fn default_provider(&self) -> Option<&str> {
        self.default_provider.as_deref()
    }

    /// List registered provider ids.
    pub fn provider_ids(&self) -> Vec<String> {
        self.providers.keys().cloned().collect()
    }

    /// Get a provider by id.
    pub fn provider(&self, id: &str) -> Result<Arc<dyn InferenceProvider>> {
        self.providers
            .get(id)
            .cloned()
            .ok_or_else(|| Error::ProviderNotFound(id.to_owned()))
    }

    /// Get a provider by id or the default provider.
    pub fn provider_or_default(&self, id: Option<&str>) -> Result<Arc<dyn InferenceProvider>> {
        let id = id
            .map(str::to_owned)
            .or_else(|| self.default_provider.clone())
            .ok_or_else(|| Error::Config("no provider registered".to_owned()))?;
        self.provider(&id)
    }

    /// Provider metadata for UIs.
    pub fn provider_infos(&self) -> Vec<ProviderInfo> {
        self.providers.values().map(|p| p.info()).collect()
    }

    /// List models for a provider (or default).
    pub async fn list_models(&self, provider: Option<&str>) -> Result<Vec<ModelInfo>> {
        self.provider_or_default(provider)?.list_models().await
    }

    /// List models from all providers. Errors are returned per-provider.
    pub async fn list_all_models(&self) -> Vec<(String, Result<Vec<ModelInfo>>)> {
        let mut out = Vec::new();
        for (id, provider) in &self.providers {
            let models = provider.list_models().await;
            out.push((id.clone(), models));
        }
        out
    }

    /// Send a chat request to a provider (or default).
    pub async fn chat(&self, provider: Option<&str>, request: ChatRequest) -> Result<ChatResponse> {
        self.provider_or_default(provider)?.chat(request).await
    }

    /// Stream a chat request to a provider (or default) as unified stream events.
    #[cfg(feature = "streaming")]
    pub async fn chat_stream(
        &self,
        provider: Option<&str>,
        request: ChatRequest,
    ) -> Result<scoville_domain::port::EventStream> {
        self.provider_or_default(provider)?
            .chat_stream(request)
            .await
    }

    /// Estimated cost of a chat response in USD, if pricing is registered for
    /// its (provider, model) pair and the response reports tokens.
    /// `None` otherwise — never a guessed number.
    ///
    /// The caller does not name a model: the response already carries the
    /// provider and model it came back from, so resolution is automatic.
    /// Local servers have no price to report, so registering rates with
    /// [`Self::register_pricing`] is the normal path, not a workaround.
    ///
    /// When this returns `None`, [`Self::cost_gap`] says why.
    pub fn estimate_cost(&self, response: &ChatResponse) -> Option<UsageCost> {
        let pricing = self.resolve_pricing(&response.provider, &response.model)?;
        calculate_cost(&pricing, &response.usage)
    }

    /// Why [`Self::estimate_cost`] returned `None`, or `None` when it did not.
    ///
    /// The two ways a call goes unpriced want different responses: an
    /// [`CostGap::UnpricedModel`] is a model nobody registered, while a
    /// [`CostGap::NoTokensReported`] is this provider staying quiet about tokens
    /// on this response. Collapsing both into `None` hides which one you have.
    pub fn cost_gap(&self, response: &ChatResponse) -> Option<CostGap> {
        let Some(pricing) = self.resolve_pricing(&response.provider, &response.model) else {
            return Some(CostGap::UnpricedModel {
                provider: response.provider.clone(),
                model: response.model.clone(),
            });
        };
        calculate_cost(&pricing, &response.usage)
            .is_none()
            .then_some(CostGap::NoTokensReported)
    }

    /// Resolve the registered pricing for a (provider, model) pair without
    /// costing anything.
    ///
    /// `None` when nobody registered the pair — scoville never invents a price
    /// for an unknown model.
    pub fn resolve_pricing(&self, provider: &str, model: &str) -> Option<ModelPricing> {
        self.pricing
            .get(provider)
            .and_then(|models| models.get(model))
            .cloned()
    }

    /// Query auth status for a provider that supports it.
    pub async fn auth_status(&self, provider: &str) -> Result<AuthStatus> {
        let auth = self.auth.get(provider).cloned().ok_or_else(|| {
            Error::Unsupported(format!("provider '{provider}' does not expose auth status"))
        })?;
        auth.auth_status().await
    }

    /// Get login action/instructions for a provider that supports it.
    pub async fn login(&self, provider: &str, options: LoginOptions) -> Result<LoginAction> {
        let auth = self.auth.get(provider).cloned().ok_or_else(|| {
            Error::Unsupported(format!("provider '{provider}' does not expose login flow"))
        })?;
        auth.login(options).await
    }

    /// Logout from a provider that supports it.
    pub async fn logout(&self, provider: &str) -> Result<()> {
        let auth = self.auth.get(provider).cloned().ok_or_else(|| {
            Error::Unsupported(format!("provider '{provider}' does not expose logout"))
        })?;
        auth.logout().await
    }

    /// Convenience: return a compact "harness info" snapshot.
    pub async fn harness_snapshot(&self) -> HarnessSnapshot {
        let mut models = BTreeMap::new();
        for (id, provider) in &self.providers {
            models.insert(
                id.clone(),
                provider.list_models().await.map_err(|e| e.to_string()),
            );
        }
        let mut auth = BTreeMap::new();
        for (id, provider) in &self.auth {
            auth.insert(
                id.clone(),
                provider.auth_status().await.map_err(|e| e.to_string()),
            );
        }
        HarnessSnapshot {
            default_provider: self.default_provider.clone(),
            providers: self.provider_infos(),
            models,
            auth,
        }
    }
}

/// Snapshot of providers, models and auth status for harness UIs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HarnessSnapshot {
    pub default_provider: Option<String>,
    pub providers: Vec<ProviderInfo>,
    pub models: std::collections::BTreeMap<String, std::result::Result<Vec<ModelInfo>, String>>,
    pub auth: std::collections::BTreeMap<String, std::result::Result<AuthStatus, String>>,
}
