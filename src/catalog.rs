//! Built-in model catalog for the providers scoville implements.
//!
//! The numbers are derived from the pi-ai provider catalog, not typed by hand,
//! so prices track a catalog that someone else maintains. `src/prices.json`
//! records its own `source`, `pi_version` and `generated_at`.
//!
//! Each entry carries what the source publishes about a model: its rates and,
//! where the source lists them, its context limits ([`ModelLimits`]).
//!
//! The point of this module is that callers do not have to name a model to get a
//! cost. [`Client::estimate_cost`](crate::Client::estimate_cost) already holds a
//! [`ChatResponse`](crate::types::ChatResponse) carrying `provider` and `model`,
//! so lookup is automatic: registered pricing wins, the catalog is the fallback.
//!
//! Coverage is exactly the four providers scoville can talk to: `anthropic`,
//! `openrouter`, `copilot` (GitHub Copilot) and `openai` (an OpenAI-compatible
//! provider configured with the id `openai`). Local backends and any other
//! OpenAI-compatible id are deliberately absent — scoville has no price for them
//! and returning zero would be a lie.

use crate::cost::ModelPricing;
use crate::types::ModelLimits;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Provenance string carried by the generated catalog file.
const PRICE_CATALOG: &str = include_str!("prices.json");

/// Where the bundled prices came from, as recorded at generation time.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct CatalogMeta {
    pub source: String,
    pub unit: String,
    #[serde(default)]
    pub pi_version: Option<u32>,
    #[serde(default)]
    pub generated_at: Option<String>,
}

/// One catalog entry: what the source says about a model.
#[derive(Debug, Deserialize)]
struct CatalogEntry {
    pricing: ModelPricing,
    context_window: Option<u32>,
    max_output_tokens: Option<u32>,
}

impl CatalogEntry {
    /// The context limits this entry publishes.
    fn limits(&self) -> ModelLimits {
        ModelLimits {
            context_window: self.context_window,
            max_output_tokens: self.max_output_tokens,
        }
    }
}

#[derive(Debug, Deserialize)]
struct CatalogFile {
    #[serde(flatten)]
    meta: CatalogMeta,
    providers: BTreeMap<String, BTreeMap<String, CatalogEntry>>,
}

fn catalog() -> &'static CatalogFile {
    static CATALOG: OnceLock<CatalogFile> = OnceLock::new();
    // The embedded JSON is generated and tested at build time; a parse failure
    // here would be a broken release, so surfacing the panic is the honest move
    // rather than degrading every lookup to `None`.
    CATALOG.get_or_init(|| serde_json::from_str(PRICE_CATALOG).expect("prices.json must parse"))
}

/// Provenance of a resolved price list: did the harness register it, or did the
/// built-in catalog supply it?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingSource {
    /// Registered via [`Client::register_pricing`](crate::Client::register_pricing).
    Registered,
    /// Matched in the bundled catalog.
    Catalog,
}

impl PricingSource {
    /// Short label for logs and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Catalog => "catalog",
        }
    }
}

/// A price list plus where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPricing {
    /// The rates to bill with.
    pub pricing: ModelPricing,
    /// Whether the harness registered these or the catalog supplied them.
    pub source: PricingSource,
}

/// Normalize a model id for catalog lookup.
///
/// Providers disagree on cosmetic details that do not change the price: pi marks
/// "latest" aliases with a leading `~`, and some vendors append a release date.
/// Stripping both lets `~openai/gpt-5.3-codex` and `gpt-5.3-codex-2025-09-19`
/// resolve instead of silently costing nothing.
fn normalize(model: &str) -> String {
    let trimmed = model.trim().trim_start_matches('~');
    let without_date = strip_release_date(trimmed);
    without_date.to_lowercase()
}

/// Drop a trailing `-YYYYMMDD` / `-YYYY-MM-DD` release suffix, if present.
///
/// Only a well-formed date is stripped, so ids that merely end in digits
/// (`claude-fable-5`, `gpt-5-mini`) survive untouched.
fn strip_release_date(model: &str) -> &str {
    let parts: Vec<&str> = model.split('-').collect();
    let all_digits = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());

    // Compact form: `gpt-5-20250919`.
    if let Some((last, head)) = parts.split_last()
        && all_digits(last)
        && last.len() == 8
        && !head.is_empty()
    {
        return model.strip_suffix(&format!("-{last}")).unwrap_or(model);
    }
    // Dashed form: `gpt-5-2025-09-19`.
    if parts.len() >= 3 {
        let (day, month, year) = (
            &parts[parts.len() - 1],
            &parts[parts.len() - 2],
            &parts[parts.len() - 3],
        );
        if all_digits(day)
            && day.len() == 2
            && all_digits(month)
            && month.len() == 2
            && all_digits(year)
            && year.len() == 4
        {
            let keep = parts.len() - 3;
            if keep > 0 {
                return model
                    .strip_suffix(&format!("-{}-{}-{}", year, month, day))
                    .unwrap_or(model);
            }
        }
    }
    model
}

impl CatalogMeta {
    /// Provenance of the bundled catalog.
    pub fn bundled() -> Self {
        catalog().meta.clone()
    }
}

/// Look up pricing for a (provider, model) pair in the bundled catalog.
///
/// Matching is exact first. Only when that misses does it normalize
/// (case-insensitive, `~` and release date stripped), and then only if every
/// entry that normalizes to the same key agrees on price.
///
/// That guard matters: dated snapshots do not always share their base model's
/// rate — `openai/gpt-4o-2024-05-13` is twice the price of `openai/gpt-4o`. So
/// an id that normalizes onto a group with divergent prices resolves to `None`
/// rather than to whichever entry the map happened to visit first. Scoville
/// never invents a price.
pub fn lookup(provider: &str, model: &str) -> Option<ModelPricing> {
    resolve(provider, model, |entry| entry.pricing.clone())
}

/// Look up the context limits the catalog publishes for a (provider, model) pair.
///
/// `None` when the pair is unknown, and also when the entry carries no limits:
/// a model the source describes without a window has no window to report, and an
/// empty [`ModelLimits`] would only invite a harness to divide by zero.
///
/// Matching follows [`lookup`] exactly — exact id first, then normalization, and
/// a normalized id resolves only when every entry it lands on agrees.
pub fn limits(provider: &str, model: &str) -> Option<ModelLimits> {
    resolve(provider, model, CatalogEntry::limits).filter(|limits| !limits.is_empty())
}

/// Resolve one field of a catalog entry, applying the matching rules above.
fn resolve<T>(provider: &str, model: &str, pick: impl Fn(&CatalogEntry) -> T) -> Option<T>
where
    T: PartialEq,
{
    let providers = &catalog().providers;
    let models = providers.get(provider)?;

    // An exact id keeps its own listed values, whatever its siblings carry.
    if let Some(hit) = models.get(model) {
        return Some(pick(hit));
    }

    let normalized = normalize(model);
    let mut matches = models
        .iter()
        .filter(|(key, _)| normalize(key) == normalized)
        .map(|(_, entry)| pick(entry));

    let first = matches.next()?;
    // Ambiguous normalization: agree on the field or say nothing.
    if matches.any(|other| other != first) {
        return None;
    }
    Some(first)
}

/// Every model id the catalog prices for one provider, sorted.
pub fn models_for(provider: &str) -> Vec<&'static str> {
    catalog()
        .providers
        .get(provider)
        .map(|models| models.keys().map(String::as_str).collect())
        .unwrap_or_default()
}

/// Every provider the catalog covers, sorted.
pub fn providers() -> Vec<&'static str> {
    catalog().providers.keys().map(String::as_str).collect()
}

/// Number of priced models in the catalog.
pub fn model_count() -> usize {
    catalog().providers.values().map(BTreeMap::len).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalog_parses_and_covers_the_implemented_providers() {
        assert!(model_count() > 0);
        for provider in ["anthropic", "openrouter", "copilot", "openai"] {
            assert!(
                providers().contains(&provider),
                "catalog must cover {provider}"
            );
            assert!(!models_for(provider).is_empty());
        }
    }

    #[test]
    fn provenance_is_reported() {
        let meta = CatalogMeta::bundled();
        assert!(meta.source.contains("pi"));
        assert_eq!(meta.unit, "USD per 1M tokens");
    }

    #[test]
    fn exact_and_normalized_ids_both_resolve() {
        let exact = lookup("anthropic", "claude-haiku-4-5").expect("priced");
        assert_eq!(exact.input, 1.0);

        // pi's `~` alias marker and a release-date suffix must not break lookup.
        for alias in [
            "~claude-haiku-4-5",
            "CLAUDE-HAIKU-4-5",
            "claude-haiku-4-5-20251015",
        ] {
            let hit = lookup("anthropic", alias).expect("normalized lookup");
            assert_eq!(hit.input, exact.input, "{alias} should match");
        }
    }

    #[test]
    fn divergent_snapshots_are_not_guessed_at() {
        // `openai/gpt-4o-2024-05-13` costs twice what `openai/gpt-4o` does, so an
        // id that normalizes onto that group must resolve to nothing rather than
        // to whichever snapshot the map visited first.
        assert_eq!(
            lookup("openrouter", "openai/gpt-4o-2024-05-13").map(|p| p.input),
            Some(5.0)
        );
        assert_eq!(
            lookup("openrouter", "openai/gpt-4o").map(|p| p.input),
            Some(2.5)
        );
        assert_eq!(
            lookup("openrouter", "openai/gpt-4o-1999-01-01"),
            None,
            "an unknown snapshot must not inherit a guessed rate"
        );
    }

    #[test]
    fn router_aliases_are_not_priced_as_free() {
        // A router dispatches to some other model, so its price is unknown. The
        // source lists these at 0/0; reporting that as a real zero would call a
        // paid call free. They must simply be absent.
        for alias in [
            "auto",
            "openrouter/auto",
            "openrouter/fusion",
            "openrouter/pareto-code",
            "typesafe/jev-router",
        ] {
            assert_eq!(
                lookup("openrouter", alias),
                None,
                "{alias} is a router, not a priced model"
            );
        }
    }

    #[test]
    fn genuinely_free_models_keep_their_real_zero() {
        // These cost nothing, so zero is the honest answer, not a placeholder.
        let pricing = lookup("openrouter", "z-ai/glm-5.3:free").expect("priced free");
        assert_eq!(pricing.input, 0.0);
        assert_eq!(pricing.output, 0.0);
    }

    #[test]
    fn unknown_provider_or_model_yields_nothing() {
        assert_eq!(lookup("llamacpp", "llama3"), None);
        assert_eq!(lookup("anthropic", "not-a-model"), None);
        assert!(models_for("llamacpp").is_empty());
    }

    #[test]
    fn release_date_stripping_only_touches_real_dates() {
        assert_eq!(strip_release_date("gpt-5-20250919"), "gpt-5");
        assert_eq!(strip_release_date("gpt-5-2025-09-19"), "gpt-5");
        // Not a date: leave the id alone.
        assert_eq!(strip_release_date("claude-fable-5"), "claude-fable-5");
        assert_eq!(strip_release_date("gpt-5-mini"), "gpt-5-mini");
    }

    #[test]
    fn catalog_prices_carry_cache_rates_where_the_source_has_them() {
        let pricing = lookup("anthropic", "claude-haiku-4-5").expect("priced");
        assert!(pricing.cache_read.is_some(), "cache rate should be present");
        assert!(pricing.cache_write.is_some());
    }

    #[test]
    fn catalog_publishes_context_limits_for_the_models_that_have_them() {
        let limits = limits("anthropic", "claude-fable-5").expect("limits");
        assert_eq!(limits.context_window, Some(1_000_000));
        assert_eq!(limits.max_output_tokens, Some(128_000));
        assert!(!limits.is_empty());
    }

    #[test]
    fn limits_follow_the_same_matching_rules_as_prices() {
        // Normalization must not cost the limits: an alias resolves to the same
        // window the exact id does.
        let exact = limits("anthropic", "claude-fable-5").expect("limits");
        for alias in [
            "~claude-fable-5",
            "CLAUDE-FABLE-5",
            "claude-fable-5-20260101",
        ] {
            assert_eq!(
                limits("anthropic", alias),
                Some(exact),
                "{alias} should match"
            );
        }
        // And an unknown pair has no limits to report.
        assert_eq!(limits("anthropic", "not-a-model"), None);
        assert_eq!(limits("llamacpp", "llama3"), None);
    }

    #[test]
    fn limits_are_never_reported_empty() {
        // The guard `limits()` applies: every model it answers for carries at
        // least one limit, so no caller ever receives a struct whose window is
        // `None` and then divides by it. Checked across the whole catalog rather
        // than one hand-picked model.
        let mut checked = 0;
        for provider in providers() {
            for model in models_for(provider) {
                if let Some(limits) = limits(provider, model) {
                    assert!(
                        !limits.is_empty(),
                        "{provider}/{model} reported empty limits"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "the catalog should publish some limits");
    }
}
