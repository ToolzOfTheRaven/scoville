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
    catalog::{self, PricingSource, ResolvedPricing},
    cost::{CostGap, ModelPricing, UsageCost, calculate_cost},
    error::{Error, Result},
    provider::{
        AuthProvider, AuthStatus, InferenceProvider, LoginAction, LoginOptions, ProviderInfo,
    },
    types::{ChatRequest, ChatResponse, ContextGauge, ModelInfo, ModelLimits},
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

    /// Create a client preloaded with common providers from environment/config.
    ///
    /// - `anthropic`: always registered (uses `ANTHROPIC_API_KEY` or Claude Code CLI credentials)
    /// - `openrouter`: uses `OPENROUTER_API_KEY` when present
    /// - `copilot`: always registered in CLI mode (`copilot login` / `COPILOT_GITHUB_TOKEN`)
    #[cfg(feature = "native-providers")]
    pub fn from_env() -> Result<Self> {
        let mut client = Self::new();
        // Anthropic is always registered so auth_status/login hooks are available
        // even before the user signs in with `claude auth login`.
        let anthropic = crate::providers::AnthropicProvider::from_env()?;
        client.register_auth_provider(anthropic);
        // OpenRouter
        if std::env::var("OPENROUTER_API_KEY").is_ok() {
            let p = crate::providers::OpenRouterProvider::from_env()?;
            client.register_auth_provider(p);
        }
        // Copilot CLI mode reports status and can import CLI credentials on login.
        let copilot = crate::providers::CopilotProvider::from_env()?;
        client.register_auth_provider(copilot);
        Ok(client)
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
    /// This overrides the bundled catalog, so a harness can pin a negotiated
    /// rate or price a local proxy without editing catalog data. Pairs neither
    /// registered nor covered by [`crate::catalog`] honestly yield `None` from
    /// [`Self::estimate_cost`].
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
        self.provider(&self.provider_id_or_default(id)?)
    }

    /// The id a caller named, or the default provider's.
    ///
    /// Returned as a `String` because callers that act on the listing — filling
    /// in catalog limits, say — need the id, not just the provider behind it.
    fn provider_id_or_default(&self, id: Option<&str>) -> Result<String> {
        id.map(str::to_owned)
            .or_else(|| self.default_provider.clone())
            .ok_or_else(|| Error::Config("no provider registered".to_owned()))
    }

    /// Provider metadata for UIs.
    pub fn provider_infos(&self) -> Vec<ProviderInfo> {
        self.providers.values().map(|p| p.info()).collect()
    }

    /// List models for a provider (or default).
    ///
    /// Models the provider lists without a context window get the catalog's, so
    /// a picker has a number to show when the backend has none.
    pub async fn list_models(&self, provider: Option<&str>) -> Result<Vec<ModelInfo>> {
        let id = self.provider_id_or_default(provider)?;
        let models = self.provider(&id)?.list_models().await?;
        Ok(self.with_catalog_limits(&id, models))
    }

    /// List models from all providers. Errors are returned per-provider.
    pub async fn list_all_models(&self) -> Vec<(String, Result<Vec<ModelInfo>>)> {
        let mut out = Vec::new();
        for (id, provider) in &self.providers {
            let models = provider.list_models().await;
            out.push((
                id.clone(),
                models.map(|models| self.with_catalog_limits(id, models)),
            ));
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

    /// Estimated cost of a chat response in USD, if pricing is known for its
    /// (provider, model) pair and the response reports tokens.
    /// `None` otherwise — never a guessed number.
    ///
    /// The caller does not name a model: the response already carries the
    /// provider and model it came back from, so resolution is automatic.
    /// Registered pricing wins, then the bundled catalog. See
    /// [`Self::resolve_pricing`] to ask which supplied the rates.
    ///
    /// When this returns `None`, [`Self::cost_gap`] says why.
    pub fn estimate_cost(&self, response: &ChatResponse) -> Option<UsageCost> {
        let pricing = self
            .resolve_pricing(&response.provider, &response.model)?
            .pricing;
        calculate_cost(&pricing, &response.usage)
    }

    /// Why [`Self::estimate_cost`] returned `None`, or `None` when it did not.
    ///
    /// The two ways a call goes unpriced want different responses: an
    /// [`CostGap::UnpricedModel`] is a catalog gap worth filing, while a
    /// [`CostGap::NoTokensReported`] is this provider staying quiet about tokens
    /// on this response. Collapsing both into `None` hides which one you have.
    pub fn cost_gap(&self, response: &ChatResponse) -> Option<CostGap> {
        let Some(pricing) = self.resolve_pricing(&response.provider, &response.model) else {
            return Some(CostGap::UnpricedModel {
                provider: response.provider.clone(),
                model: response.model.clone(),
            });
        };
        calculate_cost(&pricing.pricing, &response.usage)
            .is_none()
            .then_some(CostGap::NoTokensReported)
    }

    /// Resolve pricing for a (provider, model) pair without costing anything.
    ///
    /// Registered pricing takes precedence over the catalog. `None` when neither
    /// knows the pair — scoville never invents a price for an unknown model.
    pub fn resolve_pricing(&self, provider: &str, model: &str) -> Option<ResolvedPricing> {
        // No `?` here: an unregistered provider must still reach the catalog.
        let registered = self
            .pricing
            .get(provider)
            .and_then(|models| models.get(model));
        if let Some(pricing) = registered {
            return Some(ResolvedPricing {
                pricing: pricing.clone(),
                source: PricingSource::Registered,
            });
        }
        catalog::lookup(provider, model).map(|pricing| ResolvedPricing {
            pricing,
            source: PricingSource::Catalog,
        })
    }

    /// Context limits the catalog publishes for a (provider, model) pair.
    ///
    /// `None` when the pair is unknown or the source lists no limits. A harness
    /// that knows better — a local server's configured window, say — builds a
    /// [`ContextGauge`] from its own number instead.
    pub fn model_limits(&self, provider: &str, model: &str) -> Option<ModelLimits> {
        catalog::limits(provider, model)
    }

    /// How much of the model's context window a response occupied.
    ///
    /// The window comes from the catalog for the response's own provider and
    /// model, so — like [`Self::estimate_cost`] — the caller names nothing.
    /// `None` when the catalog publishes no window for that model, or when the
    /// response reported no input tokens at all.
    ///
    /// [`Self::cost_gap`] is the cost-side analogue: both answers degrade to
    /// `None` rather than inventing a number.
    pub fn context_gauge(&self, response: &ChatResponse) -> Option<ContextGauge> {
        let limits = self
            .model_limits(&response.provider, &response.model)?
            .context_window?;
        ContextGauge::new(limits, &response.usage)
    }

    /// Fill in catalog context limits for models the provider listed without them.
    ///
    /// A provider's own number wins: this only fills gaps, so a backend that
    /// reports a window is never overridden by a catalog that disagrees.
    fn with_catalog_limits(&self, provider: &str, models: Vec<ModelInfo>) -> Vec<ModelInfo> {
        models
            .into_iter()
            .map(|mut info| {
                if let Some(limits) = self.model_limits(provider, &info.id) {
                    info.fill_limits_from(&limits);
                }
                info
            })
            .collect()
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
                provider
                    .list_models()
                    .await
                    .map_err(|e| e.to_string())
                    .map(|models| self.with_catalog_limits(id, models)),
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

    #[test]
    fn catalog_prices_a_response_without_any_registration() {
        let client = Client::new();
        let response = ChatResponse {
            provider: "anthropic".into(),
            model: "claude-haiku-4-5".into(),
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
        let resolved = client
            .resolve_pricing("anthropic", "claude-haiku-4-5")
            .expect("catalog pricing");
        assert_eq!(resolved.source, PricingSource::Catalog);

        let cost = client.estimate_cost(&response).expect("cost");
        assert!((cost.total - 1.0).abs() < 1e-12, "got {}", cost.total);
    }

    /// The two ways a call goes unpriced are different problems: a catalog gap
    /// versus a provider that stayed quiet about tokens. `cost_gap` must tell
    /// them apart instead of collapsing both into `None`.
    #[test]
    fn cost_gap_distinguishes_an_unpriced_model_from_silent_tokens() {
        let client = Client::new();
        let mut response = ChatResponse {
            provider: "anthropic".into(),
            model: "claude-haiku-4-5".into(),
            message: Message::assistant("ok"),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        };

        // Priced model, no tokens: nothing to multiply, and it says so.
        assert_eq!(client.cost_gap(&response), Some(CostGap::NoTokensReported));

        // Same silent response, model nobody prices: a catalog gap.
        response.model = "not-in-the-catalog".into();
        assert_eq!(
            client.cost_gap(&response),
            Some(CostGap::UnpricedModel {
                provider: "anthropic".into(),
                model: "not-in-the-catalog".into(),
            })
        );

        // Tokens arrive: no gap at all.
        response.model = "claude-haiku-4-5".into();
        response.usage.prompt_tokens = Some(1_000);
        assert_eq!(client.cost_gap(&response), None);
        assert!(client.estimate_cost(&response).is_some());
    }

    #[test]
    fn registered_pricing_overrides_the_catalog() {
        let mut client = Client::new();
        client.register_pricing("anthropic", "claude-haiku-4-5", ModelPricing::new(7.0, 7.0));
        let resolved = client
            .resolve_pricing("anthropic", "claude-haiku-4-5")
            .expect("registered pricing");
        assert_eq!(resolved.source, PricingSource::Registered);
        assert_eq!(resolved.pricing.input, 7.0);
    }

    #[test]
    fn unpriced_local_provider_still_costs_nothing() {
        let client = Client::new();
        // Local backends have no catalog entry: honesty over a convenient zero.
        assert_eq!(client.resolve_pricing("ollama", "llama3"), None);
        assert_eq!(client.model_limits("ollama", "llama3"), None);
    }

    /// The gauge reads the window out of the catalog for the response's own
    /// model, so a harness measures context occupancy without naming anything.
    #[test]
    fn context_gauge_comes_from_the_catalog_without_setup() {
        let client = Client::new();
        let response = ChatResponse {
            provider: "anthropic".into(),
            model: "claude-fable-5".into(),
            message: Message::assistant("ok"),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage {
                prompt_tokens: Some(250_000),
                cache_read_tokens: Some(750_000),
                ..Usage::default()
            },
            raw: None,
        };

        let gauge = client.context_gauge(&response).expect("gauge");
        assert_eq!(gauge.window(), 1_000_000);
        // Cached tokens occupy the window even though they bill at a discount.
        assert_eq!(gauge.used(), 1_000_000);
        assert!((gauge.fraction() - 1.0).abs() < 1e-12);

        // A model the catalog does not know has no window to measure against.
        let unknown = ChatResponse {
            model: "not-in-the-catalog".into(),
            ..response
        };
        assert_eq!(client.context_gauge(&unknown), None);
    }

    /// Listings get the catalog's window only where the provider left a gap: a
    /// backend that reports its own number is never overridden.
    #[tokio::test]
    async fn listings_fill_gaps_but_keep_what_the_provider_said() {
        struct Listing;

        #[async_trait]
        impl InferenceProvider for Listing {
            fn id(&self) -> &str {
                "anthropic"
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>> {
                Ok(vec![
                    ModelInfo {
                        id: "claude-fable-5".into(),
                        display_name: None,
                        context_window: None,
                        max_output_tokens: None,
                        capabilities: vec![],
                        owned_by: None,
                        raw: None,
                    },
                    ModelInfo {
                        id: "claude-haiku-4-5".into(),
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

        // A blank window comes from the catalog, and so does the output ceiling.
        assert_eq!(models[0].context_window, Some(1_000_000));
        assert_eq!(models[0].max_output_tokens, Some(128_000));
        // The provider's own window wins over the catalog's 200_000, while its
        // blank ceiling is still filled — the rule is per field, not per model.
        assert_eq!(models[1].context_window, Some(123_456));
        assert_eq!(models[1].max_output_tokens, Some(64_000));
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
