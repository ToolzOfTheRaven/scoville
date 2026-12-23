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

use crate::{
    cost::{CostGap, ModelPricing, UsageCost, calculate_cost},
    error::{Error, Result},
    provider::{
        AuthProvider, AuthStatus, InferenceProvider, LoginAction, LoginOptions, ProviderInfo,
    },
    types::{ChatRequest, ChatResponse, ModelInfo},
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

    /// Register a local inference server from a [`crate::providers::LocalProfile`].
    #[cfg(feature = "local")]
    pub fn register_local(&mut self, profile: crate::providers::LocalProfile) -> Result<&mut Self> {
        self.register_provider(profile.into_provider()?);
        Ok(self)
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
    ) -> Result<crate::streaming::EventStream> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatRequest, ChatResponse, FinishReason, Message, ModelInfo, Usage};
    use async_trait::async_trait;

    struct Dummy;

    #[async_trait]
    impl InferenceProvider for Dummy {
        fn id(&self) -> &str {
            "dummy"
        }
        async fn list_models(&self) -> Result<Vec<ModelInfo>> {
            Ok(vec![ModelInfo {
                id: "dummy-model".into(),
                display_name: None,
                context_window: None,
                max_output_tokens: None,
                capabilities: vec![],
                owned_by: None,
                raw: None,
            }])
        }
        async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
            let text = request
                .messages
                .last()
                .map(|m| m.content.text())
                .unwrap_or_default();
            Ok(ChatResponse {
                provider: "dummy".into(),
                model: request.model.unwrap_or_else(|| "dummy-model".into()),
                message: Message::assistant(format!("echo: {text}")),
                finish_reason: Some(FinishReason::Stop),
                usage: Usage::default(),
                raw: None,
            })
        }
    }

    #[tokio::test]
    async fn register_and_chat() {
        let mut client = Client::new();
        client.register_provider(Dummy);
        let resp = client
            .chat(None, ChatRequest::new(vec![Message::user("hi")]))
            .await
            .unwrap();
        assert_eq!(resp.text(), "echo: hi");
        assert_eq!(client.default_provider(), Some("dummy"));
    }

    #[test]
    fn estimate_cost_needs_pricing_and_tokens() {
        let mut client = Client::new();
        client.register_provider(Dummy);
        client.register_pricing("dummy", "dummy-model", ModelPricing::new(3.0, 15.0));
        let priced = ChatResponse {
            provider: "dummy".into(),
            model: "dummy-model".into(),
            message: Message::assistant("ok"),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage {
                prompt_tokens: Some(1_000_000),
                completion_tokens: Some(0),
                total_tokens: Some(1_000_000),
                cache_read_tokens: None,
                cache_write_tokens: None,
            },
            raw: None,
        };
        let cost = client.estimate_cost(&priced).expect("cost");
        assert!((cost.total - 3.0).abs() < 1e-12);
        // Unregistered model: honest None, not an error.
        let unpriced = ChatResponse {
            model: "some-other-model".into(),
            ..priced
        };
        assert_eq!(client.estimate_cost(&unpriced), None);
    }

    /// The two ways a call goes unpriced are different problems: a model nobody
    /// registered versus a provider that stayed quiet about tokens. `cost_gap`
    /// must tell them apart instead of collapsing both into `None`.
    #[test]
    fn cost_gap_distinguishes_an_unpriced_model_from_silent_tokens() {
        let mut client = Client::new();
        client.register_pricing("dummy", "priced-model", ModelPricing::new(3.0, 15.0));
        let mut response = ChatResponse {
            provider: "dummy".into(),
            model: "priced-model".into(),
            message: Message::assistant("ok"),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        };

        // Priced model, no tokens: nothing to multiply, and it says so.
        assert_eq!(client.cost_gap(&response), Some(CostGap::NoTokensReported));

        // Same silent response, model nobody priced: an unregistered gap.
        response.model = "not-registered".into();
        assert_eq!(
            client.cost_gap(&response),
            Some(CostGap::UnpricedModel {
                provider: "dummy".into(),
                model: "not-registered".into(),
            })
        );

        // Tokens arrive: no gap at all.
        response.model = "priced-model".into();
        response.usage.prompt_tokens = Some(1_000);
        assert_eq!(client.cost_gap(&response), None);
        assert!(client.estimate_cost(&response).is_some());
    }

    #[test]
    fn resolve_pricing_returns_registered_rates() {
        let mut client = Client::new();
        client.register_pricing("dummy", "dummy-model", ModelPricing::new(7.0, 7.0));
        let pricing = client
            .resolve_pricing("dummy", "dummy-model")
            .expect("registered pricing");
        assert_eq!(pricing.input, 7.0);
    }

    #[test]
    fn unpriced_local_provider_still_costs_nothing() {
        let client = Client::new();
        // Local backends ship unpriced: honesty over a convenient zero.
        assert_eq!(client.resolve_pricing("ollama", "llama3"), None);
    }

    /// Listings pass through untouched: the client never rewrites what a
    /// backend said, so a blank window stays blank instead of being guessed.
    #[tokio::test]
    async fn listings_pass_through_without_guessing() {
        struct Listing;

        #[async_trait]
        impl InferenceProvider for Listing {
            fn id(&self) -> &str {
                "listing"
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>> {
                Ok(vec![
                    ModelInfo {
                        id: "blank-model".into(),
                        display_name: None,
                        context_window: None,
                        max_output_tokens: None,
                        capabilities: vec![],
                        owned_by: None,
                        raw: None,
                    },
                    ModelInfo {
                        id: "reported-model".into(),
                        display_name: None,
                        context_window: Some(123_456),
                        max_output_tokens: None,
                        capabilities: vec![],
                        owned_by: None,
                        raw: None,
                    },
                ])
            }
            async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse> {
                unreachable!("listing test never chats")
            }
        }

        let mut client = Client::new();
        client.register_provider(Listing);
        let models = client.list_models(None).await.expect("models");

        // What the backend said, exactly — nothing filled in, nothing guessed.
        assert_eq!(models[0].context_window, None);
        assert_eq!(models[0].max_output_tokens, None);
        assert_eq!(models[1].context_window, Some(123_456));
        assert_eq!(models[1].max_output_tokens, None);
    }
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("providers", &self.provider_ids())
            .field("default_provider", &self.default_provider)
            .field(
                "priced_models",
                &self.pricing.values().map(|m| m.len()).sum::<usize>(),
            )
            .finish()
    }
}

/// A convenient snapshot for embedding into an existing harness.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HarnessSnapshot {
    pub default_provider: Option<String>,
    pub providers: Vec<ProviderInfo>,
    /// provider id -> models or error string
    pub models: BTreeMap<String, std::result::Result<Vec<ModelInfo>, String>>,
    /// provider id -> auth status or error string
    pub auth: BTreeMap<String, std::result::Result<AuthStatus, String>>,
}
