//! Routing policies.

use std::sync::Arc;

use gateway_core::{ChatRequest, LlmProvider, RoutingPolicy};

/// Offers every provider that supports the requested model, in the order the
/// providers were configured. Glob rules with explicit fallback chains arrive
/// in Phase 6 as a separate [`RoutingPolicy`].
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
