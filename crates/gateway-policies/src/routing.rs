//! Routing policies.

use std::sync::Arc;

use gateway_core::glob::glob_match;
use gateway_core::{Candidate, ChatRequest, LlmProvider, RoutingPolicy};

/// Offers every provider that supports the requested model, in the order the
/// providers were configured, so the first is preferred and the rest are
/// fallbacks. [`RuleRouting`] layers explicit rules on top of this.
pub struct FirstMatchRouting {
    providers: Vec<Arc<dyn LlmProvider>>,
}

impl FirstMatchRouting {
    /// Creates a router over `providers`, in priority order.
    pub fn new(providers: Vec<Arc<dyn LlmProvider>>) -> Self {
        Self { providers }
    }
}

impl RoutingPolicy for FirstMatchRouting {
    fn candidates(&self, req: &ChatRequest) -> Vec<Candidate> {
        self.providers
            .iter()
            .filter(|p| p.supports_model(&req.model))
            .cloned()
            .map(Candidate::new)
            .collect()
    }
}

/// One `[routing]` rule: models matching `model_pattern` use `targets`, in
/// order (first = primary, the rest = fallbacks). A target may rename the
/// model, which is how an alias like `fast` maps to a real model name, and how
/// a fallback provider is asked for a model it actually serves.
pub struct RoutingRule {
    pub model_pattern: String,
    pub targets: Vec<Candidate>,
}

/// Routes by ordered glob rules; models no rule matches go to `default`.
///
/// The first matching rule wins and is trusted as written: a provider named
/// in a rule is a candidate even if its own `models` list would not match, so
/// operators can route a model to a provider that serves it under that name.
/// Decorating a default policy keeps configs without rules, or with rules
/// for only some models, working unchanged.
pub struct RuleRouting {
    rules: Vec<RoutingRule>,
    default: Arc<dyn RoutingPolicy>,
}

impl RuleRouting {
    /// Creates a router from rules (checked in order) and a default policy.
    pub fn new(rules: Vec<RoutingRule>, default: Arc<dyn RoutingPolicy>) -> Self {
        Self { rules, default }
    }
}

impl RoutingPolicy for RuleRouting {
    fn candidates(&self, req: &ChatRequest) -> Vec<Candidate> {
        match self
            .rules
            .iter()
            .find(|rule| glob_match(&rule.model_pattern, &req.model))
        {
            Some(rule) => rule.targets.clone(),
            None => self.default.candidates(req),
        }
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use gateway_core::{ChatResponse, ChatStream, ProviderError};

    use super::*;

    /// A provider that only claims models matching its patterns.
    struct Named {
        name: &'static str,
        models: &'static [&'static str],
    }

    #[async_trait]
    impl LlmProvider for Named {
        fn name(&self) -> &str {
            self.name
        }
        fn supports_model(&self, model: &str) -> bool {
            self.models.iter().any(|p| glob_match(p, model))
        }
        async fn complete(&self, _: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            unreachable!("routing tests never call providers")
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            unreachable!("routing tests never call providers")
        }
    }

    fn provider(name: &'static str, models: &'static [&'static str]) -> Arc<dyn LlmProvider> {
        Arc::new(Named { name, models })
    }

    fn request(model: &str) -> ChatRequest {
        ChatRequest {
            model: model.into(),
            messages: vec![],
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    fn names(candidates: Vec<Candidate>) -> Vec<String> {
        candidates
            .iter()
            .map(|c| c.provider.name().to_owned())
            .collect()
    }

    fn router() -> RuleRouting {
        let openai = provider("openai", &["gpt-*"]);
        let anthropic = provider("anthropic", &["claude-*"]);
        let ollama = provider("ollama", &["llama*"]);
        let default =
            FirstMatchRouting::new(vec![openai.clone(), anthropic.clone(), ollama.clone()]);
        RuleRouting::new(
            vec![
                RoutingRule {
                    model_pattern: "gpt-4o*".into(),
                    targets: vec![
                        Candidate::new(openai.clone()),
                        Candidate::new(ollama.clone()),
                    ],
                },
                RoutingRule {
                    model_pattern: "gpt-*".into(),
                    targets: vec![Candidate::new(anthropic.clone())],
                },
                RoutingRule {
                    model_pattern: "fast".into(),
                    targets: vec![
                        Candidate::with_model(openai.clone(), "gpt-4o-mini"),
                        Candidate::with_model(ollama.clone(), "llama3.1"),
                    ],
                },
            ],
            Arc::new(default),
        )
    }

    #[test]
    fn first_matching_rule_wins_and_keeps_its_order() {
        assert_eq!(
            names(router().candidates(&request("gpt-4o-mini"))),
            ["openai", "ollama"]
        );
        assert_eq!(
            names(router().candidates(&request("gpt-3.5"))),
            ["anthropic"]
        );
    }

    #[test]
    fn rules_are_trusted_even_if_the_provider_does_not_list_the_model() {
        // `ollama` does not claim gpt-4o, but the rule names it as a fallback.
        let candidates = router().candidates(&request("gpt-4o"));
        assert!(candidates.iter().any(|c| c.provider.name() == "ollama"));
    }

    #[test]
    fn an_alias_maps_to_a_different_model_name_per_provider() {
        let candidates = router().candidates(&request("fast"));
        let pairs: Vec<(String, String)> = candidates
            .iter()
            .map(|c| {
                (
                    c.provider.name().to_owned(),
                    c.upstream_model("fast").to_owned(),
                )
            })
            .collect();
        assert_eq!(
            pairs,
            [
                ("openai".to_owned(), "gpt-4o-mini".to_owned()),
                ("ollama".to_owned(), "llama3.1".to_owned()),
            ]
        );
        // Plain rules keep the requested name.
        let plain = router().candidates(&request("gpt-4o"));
        assert!(plain.iter().all(|c| c.upstream_model("gpt-4o") == "gpt-4o"));
    }

    #[test]
    fn unmatched_models_use_the_default_policy() {
        assert_eq!(
            names(router().candidates(&request("claude-3"))),
            ["anthropic"]
        );
        assert_eq!(names(router().candidates(&request("llama3"))), ["ollama"]);
        assert!(router().candidates(&request("mystery")).is_empty());
    }

    #[test]
    fn first_match_routing_lists_every_supporting_provider_in_config_order() {
        let router = FirstMatchRouting::new(vec![
            provider("a", &["gpt-*"]),
            provider("b", &["claude-*"]),
            provider("c", &["gpt-*"]),
        ]);
        assert_eq!(names(router.candidates(&request("gpt-4"))), ["a", "c"]);
    }
}
