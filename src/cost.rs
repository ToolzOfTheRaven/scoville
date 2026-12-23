//! Cost estimation for chat calls.
//!
//! Rates come from two places, in this order: a [`ModelPricing`] the harness
//! registered for a (provider, model) pair, and the built-in catalog
//! ([`crate::catalog`]) as the fallback. [`calculate_cost`] turns a [`Usage`]
//! report plus those rates into a [`UsageCost`] breakdown.
//!
//! Honest degradation throughout: no pricing registered or no tokens reported
//! yields `None`, never an invented number. [`CostGap`] says which of the two
//! happened, so a caller can tell an unpriced model from a silent one.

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

impl UsageCost {
    /// A cost of nothing — the additive identity, and what an empty run sums to.
    pub const fn zero() -> Self {
        Self {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.0,
        }
    }
}

impl fmt::Display for UsageCost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "${:.6}", self.total)
    }
}

/// Add two calls' costs, bucket by bucket.
impl std::ops::Add for UsageCost {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            input: self.input + rhs.input,
            output: self.output + rhs.output,
            cache_read: self.cache_read + rhs.cache_read,
            cache_write: self.cache_write + rhs.cache_write,
            total: self.total + rhs.total,
        }
    }
}

impl std::ops::AddAssign for UsageCost {
    fn add_assign(&mut self, rhs: Self) {
        self.input += rhs.input;
        self.output += rhs.output;
        self.cache_read += rhs.cache_read;
        self.cache_write += rhs.cache_write;
        self.total += rhs.total;
    }
}

impl std::iter::Sum for UsageCost {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |acc, cost| acc + cost)
    }
}

impl<'a> std::iter::Sum<&'a UsageCost> for UsageCost {
    fn sum<I: Iterator<Item = &'a UsageCost>>(iter: I) -> Self {
        iter.cloned().sum()
    }
}

/// Why a chat call produced no cost estimate.
///
/// `estimate_cost` collapses two very different situations into `None`: a model
/// nobody priced, and a model priced but silent about its tokens. A caller
/// reporting spend wants to know which — one is a catalog gap to file, the other
/// is a provider quirk on this response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CostGap {
    /// Neither registered pricing nor the bundled catalog covers this pair.
    UnpricedModel {
        /// Provider id as reported on the response.
        provider: String,
        /// Model id as reported on the response.
        model: String,
    },
    /// Pricing is known, but the response reported no billable tokens.
    NoTokensReported,
}

impl fmt::Display for CostGap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnpricedModel { provider, model } => {
                write!(f, "no price registered for {provider}/{model}")
            }
            Self::NoTokensReported => write!(f, "the response reported no billable tokens"),
        }
    }
}

/// Running spend across several calls.
///
/// [`Client::estimate_cost`](crate::Client::estimate_cost) prices one call. A
/// harness that wants "what did this session cost" also has to know how many
/// calls it could *not* price: a total that quietly skips half the session is
/// worse than no total, so the unpriced count lives beside the sum.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CostLedger {
    total: f64,
    priced_calls: usize,
    unpriced_calls: usize,
}

impl CostLedger {
    /// Fold one `estimate_cost` result in, priced or not.
    pub fn record(&mut self, cost: Option<UsageCost>) -> &mut Self {
        match cost {
            Some(cost) => {
                self.total += cost.total;
                self.priced_calls += 1;
            }
            None => self.unpriced_calls += 1,
        }
        self
    }

    /// Total USD spent, over the calls that could be priced.
    pub fn total(&self) -> f64 {
        self.total
    }

    /// Calls that produced a number.
    pub fn priced_calls(&self) -> usize {
        self.priced_calls
    }

    /// Calls that produced no number, and so are missing from [`Self::total`].
    pub fn unpriced_calls(&self) -> usize {
        self.unpriced_calls
    }

    /// Fold another ledger in — e.g. one accumulated on another thread.
    pub fn merge(&mut self, other: &CostLedger) -> &mut Self {
        self.total += other.total;
        self.priced_calls += other.priced_calls;
        self.unpriced_calls += other.unpriced_calls;
        self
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

    fn tier(threshold: u64, input: f64, output: f64) -> PriceTier {
        PriceTier {
            input_tokens_above: threshold,
            input,
            output,
            cache_read: None,
            cache_write: None,
        }
    }

    #[test]
    fn a_request_past_the_threshold_pays_the_tier_rate() {
        let pricing = ModelPricing::new(3.0, 15.0).with_tiers(vec![tier(100_000, 6.0, 24.0)]);
        let cost = calculate_cost(&pricing, &usage(200_000, 1_000)).expect("cost");
        assert_approx(cost.input, 1.2);
        assert_approx(cost.output, 0.024);
    }

    #[test]
    fn a_request_at_or_below_the_threshold_pays_the_base_rate() {
        let pricing = ModelPricing::new(3.0, 15.0).with_tiers(vec![tier(100_000, 6.0, 24.0)]);
        // Exactly on the threshold is still the base rate: a tier applies only
        // above it, never at it.
        let at = calculate_cost(&pricing, &usage(100_000, 0)).expect("cost");
        assert_approx(at.input, 0.3);
        let below = calculate_cost(&pricing, &usage(50_000, 0)).expect("cost");
        assert_approx(below.input, 0.15);
    }

    #[test]
    fn the_highest_applicable_tier_wins_whatever_order_tiers_are_listed() {
        // Listed coarsest-first on purpose: picking the first match would bill
        // the 100k request at the 500k rate.
        let pricing = ModelPricing::new(1.0, 2.0)
            .with_tiers(vec![tier(500_000, 30.0, 90.0), tier(100_000, 6.0, 18.0)]);
        let cost = calculate_cost(&pricing, &usage(200_000, 0)).expect("cost");
        assert_approx(cost.input, 1.2);
    }

    #[test]
    fn cached_tokens_count_toward_the_tier_threshold() {
        // A long cached prompt is still a long prompt for pricing: 150k cached
        // plus 1k fresh trips a 100k tier even though fresh input alone would not.
        let pricing = ModelPricing::new(3.0, 15.0).with_tiers(vec![tier(100_000, 6.0, 24.0)]);
        let mut reported = usage(1_000, 0);
        reported.cache_read_tokens = Some(150_000);
        let cost = calculate_cost(&pricing, &reported).expect("cost");
        assert_approx(cost.input, 0.006);
        assert_approx(cost.cache_read, 0.9);
    }

    #[test]
    fn a_tier_prices_its_cache_buckets_at_its_own_input_rate() {
        // No cache rates on the tier: cached tokens cost the tier's input rate,
        // not the base one and not nothing.
        let pricing = ModelPricing::new(3.0, 15.0).with_tiers(vec![tier(100_000, 6.0, 24.0)]);
        let mut reported = usage(0, 0);
        reported.cache_write_tokens = Some(200_000);
        let cost = calculate_cost(&pricing, &reported).expect("cost");
        assert_approx(cost.cache_write, 1.2);
    }

    #[test]
    fn costs_add_bucket_by_bucket() {
        let pricing = ModelPricing::new(3.0, 15.0);
        let cost = |prompt: u32, completion: u32| {
            calculate_cost(&pricing, &usage(prompt, completion)).expect("cost")
        };

        let total = cost(1_000, 0) + cost(0, 1_000);
        assert_approx(total.input, 0.003);
        assert_approx(total.output, 0.015);
        assert_approx(total.total, 0.018);

        let mut running = cost(1_000, 0);
        running += cost(0, 1_000);
        assert_approx(running.total, 0.018);
    }

    #[test]
    fn summing_costs_starts_from_nothing() {
        assert_eq!(
            Vec::<UsageCost>::new().into_iter().sum::<UsageCost>(),
            UsageCost::zero()
        );

        let pricing = ModelPricing::new(3.0, 15.0);
        let costs: Vec<UsageCost> = (0..3)
            .map(|_| calculate_cost(&pricing, &usage(1_000, 0)).expect("cost"))
            .collect();
        assert_approx(costs.iter().sum::<UsageCost>().total, 0.009);
    }

    #[test]
    fn a_ledger_counts_the_calls_it_could_not_price() {
        let pricing = ModelPricing::new(3.0, 15.0);
        let mut ledger = CostLedger::default();
        ledger
            .record(calculate_cost(&pricing, &usage(1_000, 0)))
            .record(None)
            .record(calculate_cost(&pricing, &usage(0, 1_000)));

        assert_eq!(ledger.priced_calls(), 2);
        assert_eq!(ledger.unpriced_calls(), 1);
        assert_approx(ledger.total(), 0.003 + 0.015);
    }

    #[test]
    fn ledgers_merge_without_losing_the_unpriced_count() {
        let mut a = CostLedger::default();
        a.record(Some(UsageCost {
            input: 0.5,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.5,
        }));

        let mut b = CostLedger::default();
        b.record(None);
        a.merge(&b);

        assert_eq!(a.priced_calls(), 1);
        assert_eq!(a.unpriced_calls(), 1);
        assert_approx(a.total(), 0.5);
    }

    #[test]
    fn a_cost_gap_names_what_is_missing() {
        let unpriced = CostGap::UnpricedModel {
            provider: "ollama".into(),
            model: "llama3".into(),
        };
        assert_eq!(
            unpriced.to_string(),
            "no price registered for ollama/llama3"
        );
        assert_eq!(
            CostGap::NoTokensReported.to_string(),
            "the response reported no billable tokens"
        );
    }
}
