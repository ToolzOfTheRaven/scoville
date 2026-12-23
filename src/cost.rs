//! Cost estimation for chat calls.
//!
//! Scoville ships no price catalog — prices move faster than releases — so
//! the harness registers [`ModelPricing`] per provider/model and
//! [`calculate_cost`] turns a [`Usage`] report into a [`UsageCost`] breakdown.
//!
//! Honest degradation throughout: no pricing registered or no tokens reported
//! yields `None`, never an invented number.

use crate::types::Usage;
use serde::{Deserialize, Serialize};
use std::fmt;

/// All rates are quoted per this many tokens.
const TOKENS_PER_MILLION: f64 = 1_000_000.0;

/// Price list for one model, in USD per million tokens.
///
/// `input` and `output` are the plain rates; the cache buckets are optional
/// because not every model bills them separately. When a cache rate is
/// missing, cached tokens are priced at the plain [`Self::input`] rate — the
/// safe estimate for providers that charge no cache discount.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    /// USD per million non-cached input tokens.
    pub input: f64,
    /// USD per million output tokens.
    pub output: f64,
    /// USD per million cache-read tokens. Defaults to [`Self::input`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    /// USD per million cache-write tokens. Defaults to [`Self::input`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
    /// Long-context price tiers, applied once a request grows past a threshold.
    ///
    /// Empty for the common case. When present, the highest tier whose threshold
    /// the billed input tokens exceed replaces the plain rates entirely.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiers: Vec<PriceTier>,
}

/// A long-context price tier: these rates replace the base ones above a token
/// threshold. Mirrors the shape pi's catalog uses (`inputTokensAbove`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriceTier {
    /// Input tokens (cached and uncached alike) above which this tier applies.
    pub input_tokens_above: u64,
    /// USD per million input tokens in this tier.
    pub input: f64,
    /// USD per million output tokens in this tier.
    pub output: f64,
    /// USD per million cache-read tokens; defaults to this tier's [`Self::input`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    /// USD per million cache-write tokens; defaults to this tier's [`Self::input`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
}

impl ModelPricing {
    /// Plain input/output pricing with no cache discounts registered.
    pub fn new(input: f64, output: f64) -> Self {
        Self {
            input,
            output,
            cache_read: None,
            cache_write: None,
            tiers: Vec::new(),
        }
    }

    /// Attach long-context price tiers.
    pub fn with_tiers(mut self, tiers: Vec<PriceTier>) -> Self {
        self.tiers = tiers;
        self
    }

    /// The rates that apply to a request billing `input_tokens` tokens.
    ///
    /// Picks the highest tier strictly below the threshold, matching pi's rule:
    /// a 200k-token request on a model tiered at 100k pays the 100k rate, and a
    /// 50k request pays the base rate. Tiers do not stack or blend.
    fn rates_for(&self, input_tokens: u64) -> Rates {
        let mut best: Option<&PriceTier> = None;
        for tier in &self.tiers {
            if tier.input_tokens_above >= input_tokens {
                continue;
            }
            let better =
                best.is_none_or(|current| tier.input_tokens_above > current.input_tokens_above);
            if better {
                best = Some(tier);
            }
        }
        match best {
            Some(tier) => Rates {
                input: tier.input,
                output: tier.output,
                cache_read: tier.cache_read.unwrap_or(tier.input),
                cache_write: tier.cache_write.unwrap_or(tier.input),
            },
            None => Rates {
                input: self.input,
                output: self.output,
                cache_read: self.cache_read_rate(),
                cache_write: self.cache_write_rate(),
            },
        }
    }

    /// Register cache-read and cache-write rates (USD per million tokens).
    pub fn with_cache(mut self, cache_read: f64, cache_write: f64) -> Self {
        self.cache_read = Some(cache_read);
        self.cache_write = Some(cache_write);
        self
    }

    fn cache_read_rate(&self) -> f64 {
        self.cache_read.unwrap_or(self.input)
    }

    fn cache_write_rate(&self) -> f64 {
        self.cache_write.unwrap_or(self.input)
    }
}

/// The four rates in force for one request, after tier selection.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Rates {
    input: f64,
    output: f64,
    cache_read: f64,
    cache_write: f64,
}

/// What one chat call cost, in USD, split by billing bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageCost {
    /// Cost of non-cached input tokens.
    pub input: f64,
    /// Cost of output tokens.
    pub output: f64,
    /// Cost of cache-read tokens.
    pub cache_read: f64,
    /// Cost of cache-write tokens.
    pub cache_write: f64,
    /// Sum of the four buckets above.
    pub total: f64,
}

impl fmt::Display for UsageCost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "${:.6}", self.total)
    }
}

/// Cost of one usage report at the given pricing.
///
/// `None` when the report carries no billable tokens at all — an estimate
/// from nothing would be a lie. A missing bucket counts as zero tokens, so a
/// response that only reports prompt tokens still yields an honest (partial)
/// cost.
pub fn calculate_cost(pricing: &ModelPricing, usage: &Usage) -> Option<UsageCost> {
    let prompt = f64::from(usage.prompt_tokens.unwrap_or(0));
    let completion = f64::from(usage.completion_tokens.unwrap_or(0));
    let cache_read = f64::from(usage.cache_read_tokens.unwrap_or(0));
    let cache_write = f64::from(usage.cache_write_tokens.unwrap_or(0));
    if prompt + completion + cache_read + cache_write == 0.0 {
        return None;
    }
    // Tiers key off total billed input, cached included: a long cached prompt is
    // still a long prompt for pricing purposes.
    let billed_input = (prompt + cache_read + cache_write) as u64;
    let rates = pricing.rates_for(billed_input);
    let input = rates.input / TOKENS_PER_MILLION * prompt;
    let output = rates.output / TOKENS_PER_MILLION * completion;
    let cache_read = rates.cache_read / TOKENS_PER_MILLION * cache_read;
    let cache_write = rates.cache_write / TOKENS_PER_MILLION * cache_write;
    Some(UsageCost {
        input,
        output,
        cache_read,
        cache_write,
        total: input + output + cache_read + cache_write,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_approx(got: f64, want: f64) {
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
    }

    fn usage(prompt: u32, completion: u32) -> Usage {
        Usage {
            prompt_tokens: Some(prompt),
            completion_tokens: Some(completion),
            total_tokens: Some(prompt + completion),
            cache_read_tokens: None,
            cache_write_tokens: None,
        }
    }

    #[test]
    fn plain_pricing_scales_per_million_tokens() {
        // $3/Mtok in, $15/Mtok out — 2k in + 500 out = 0.006 + 0.0075.
        let pricing = ModelPricing::new(3.0, 15.0);
        let cost = calculate_cost(&pricing, &usage(2_000, 500)).expect("cost");
        assert_approx(cost.input, 0.006);
        assert_approx(cost.output, 0.0075);
        assert_approx(cost.total, 0.0135);
        assert_eq!(cost.cache_read, 0.0);
    }

    #[test]
    fn cache_tokens_fall_back_to_the_input_rate() {
        // No cache rates registered: cached tokens still cost the input rate,
        // never less, never silently free.
        let pricing = ModelPricing::new(3.0, 15.0);
        let mut reported = usage(0, 0);
        reported.cache_read_tokens = Some(1_000_000);
        let cost = calculate_cost(&pricing, &reported).expect("cost");
        assert_approx(cost.cache_read, 3.0);
    }

    #[test]
    fn registered_cache_rates_apply() {
        let pricing = ModelPricing::new(3.0, 15.0).with_cache(0.30, 3.75);
        let mut reported = usage(100, 100);
        reported.cache_read_tokens = Some(1_000_000);
        reported.cache_write_tokens = Some(200_000);
        let cost = calculate_cost(&pricing, &reported).expect("cost");
        assert_approx(cost.cache_read, 0.30);
        assert_approx(cost.cache_write, 0.75);
        assert_approx(cost.total, 0.30 + 0.75 + 0.0003 + 0.0015);
    }

    #[test]
    fn empty_usage_yields_no_estimate() {
        let pricing = ModelPricing::new(3.0, 15.0);
        assert_eq!(calculate_cost(&pricing, &Usage::default()), None);
        assert_eq!(calculate_cost(&pricing, &usage(0, 0)), None);
    }

    #[test]
    fn missing_output_side_still_costs_something() {
        // Only prompt tokens reported: honest partial cost, not None.
        let pricing = ModelPricing::new(3.0, 15.0);
        let reported = Usage {
            prompt_tokens: Some(1_000_000),
            ..Usage::default()
        };
        let cost = calculate_cost(&pricing, &reported).expect("cost");
        assert_approx(cost.input, 3.0);
        assert_eq!(cost.output, 0.0);
    }

    #[test]
    fn free_model_costs_zero_but_exists() {
        let pricing = ModelPricing::new(0.0, 0.0);
        let cost = calculate_cost(&pricing, &usage(10, 10)).expect("cost");
        assert_eq!(cost.total, 0.0);
    }

    #[test]
    fn pricing_serde_round_trips() {
        let pricing = ModelPricing::new(3.0, 15.0).with_cache(0.3, 3.75);
        let json = serde_json::to_string(&pricing).expect("json");
        assert_eq!(
            serde_json::from_str::<ModelPricing>(&json).expect("parse"),
            pricing
        );
        // Cache fields stay off the wire when unset.
        let plain = serde_json::to_string(&ModelPricing::new(1.0, 2.0)).expect("json");
        assert!(!plain.contains("cache"));
    }

    #[test]
    fn display_formats_the_total() {
        let cost = UsageCost {
            input: 0.001,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.001234,
        };
        assert_eq!(cost.to_string(), "$0.001234");
    }
}
