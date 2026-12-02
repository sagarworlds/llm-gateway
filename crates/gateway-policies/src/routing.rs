//! Routing policies.

use std::sync::Arc;

use gateway_core::glob::glob_match;
use gateway_core::{ChatRequest, LlmProvider, RoutingPolicy};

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
    fn candidates(&self, req: &ChatRequest) -> Vec<Arc<dyn LlmProvider>> {
        self.providers
            .iter()
            .filter(|p| p.supports_model(&req.model))
            .cloned()
            .collect()
    }
}

/// One `[routing]` rule: models matching `model_pattern` use `providers`, in
/// order (first = primary, the rest = fallbacks).
pub struct RoutingRule {
    pub model_pattern: String,
    pub providers: Vec<Arc<dyn LlmProvider>>,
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
    fn candidates(&self, req: &ChatRequest) -> Vec<Arc<dyn LlmProvider>> {
        match self
            .rules
            .iter()
            .find(|rule| glob_match(&rule.model_pattern, &req.model))
        {
            Some(rule) => rule.providers.clone(),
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

    fn names(candidates: Vec<Arc<dyn LlmProvider>>) -> Vec<String> {
        candidates.iter().map(|p| p.name().to_owned()).collect()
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
                    providers: vec![openai.clone(), ollama.clone()],
                },
                RoutingRule {
                    model_pattern: "gpt-*".into(),
                    providers: vec![anthropic.clone()],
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
        assert!(candidates.iter().any(|p| p.name() == "ollama"));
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
