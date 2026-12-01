//! Pricing from the `[pricing]` config table.

use gateway_core::glob::glob_match;
use gateway_core::{PricingTable, Usage};

/// Tokens per price unit: prices are quoted in USD per 1M tokens.
const TOKENS_PER_UNIT: f64 = 1_000_000.0;

/// Price for models matching `pattern` (`provider/model`, `*` wildcards).
#[derive(Debug, Clone, PartialEq)]
pub struct PriceEntry {
    pub pattern: String,
    pub input_per_million: f64,
    pub output_per_million: f64,
}

/// [`PricingTable`] over configured entries.
pub struct ConfigPricingTable {
    entries: Vec<PriceEntry>,
}

impl ConfigPricingTable {
    /// Creates a table from price entries.
    pub fn new(entries: Vec<PriceEntry>) -> Self {
        Self { entries }
    }

    /// The most specific matching entry: the pattern with the most literal
    /// (non-`*`) characters wins, so `openai/gpt-4o-mini` beats `openai/gpt-*`
    /// regardless of config order. Ties go to the earlier entry.
    fn lookup(&self, provider: &str, model: &str) -> Option<&PriceEntry> {
        let key = format!("{provider}/{model}");
        let mut best: Option<&PriceEntry> = None;
        for entry in self.entries.iter().filter(|e| glob_match(&e.pattern, &key)) {
            if best.is_none_or(|b| specificity(&entry.pattern) > specificity(&b.pattern)) {
                best = Some(entry);
            }
        }
        best
    }
}

fn specificity(pattern: &str) -> usize {
    pattern.chars().filter(|c| *c != '*').count()
}

/// Cost in USD of `usage` at `entry`'s per-million-token prices.
fn cost(entry: &PriceEntry, usage: &Usage) -> f64 {
    (f64::from(usage.prompt_tokens) * entry.input_per_million
        + f64::from(usage.completion_tokens) * entry.output_per_million)
        / TOKENS_PER_UNIT
}

impl PricingTable for ConfigPricingTable {
    fn cost_usd(&self, provider: &str, model: &str, usage: &Usage) -> f64 {
        match self.lookup(provider, model) {
            Some(entry) => cost(entry, usage),
            None => {
                // Recording a zero cost silently would understate spend.
                tracing::warn!(
                    provider,
                    model,
                    "no [pricing] entry matches; cost recorded as 0"
                );
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(pattern: &str, input: f64, output: f64) -> PriceEntry {
        PriceEntry {
            pattern: pattern.into(),
            input_per_million: input,
            output_per_million: output,
        }
    }

    fn usage(prompt: u32, completion: u32) -> Usage {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
        }
    }

    #[test]
    fn computes_cost_per_million_tokens() {
        let table = ConfigPricingTable::new(vec![entry("openai/gpt-4o-mini", 0.15, 0.60)]);
        let c = table.cost_usd("openai", "gpt-4o-mini", &usage(1_000_000, 500_000));
        assert!((c - 0.45).abs() < 1e-12, "{c}");
    }

    #[test]
    fn most_specific_pattern_wins_regardless_of_order() {
        let table = ConfigPricingTable::new(vec![
            entry("openai/*", 1.0, 1.0),
            entry("openai/gpt-4o-mini", 2.0, 2.0),
        ]);
        let c = table.cost_usd("openai", "gpt-4o-mini", &usage(1_000_000, 0));
        assert!((c - 2.0).abs() < 1e-12);
        let other = table.cost_usd("openai", "gpt-4", &usage(1_000_000, 0));
        assert!((other - 1.0).abs() < 1e-12);
    }

    #[test]
    fn unpriced_model_costs_zero() {
        let table = ConfigPricingTable::new(vec![entry("openai/*", 1.0, 1.0)]);
        assert_eq!(table.cost_usd("ollama", "llama3", &usage(10, 10)), 0.0);
    }
}
