//! Response-cache stage: lookup before the provider call, store after it.

use std::sync::Arc;

use crate::pipeline::RequestContext;
use crate::traits::{CacheKeyStrategy, ResponseCache};
use crate::types::{CacheKey, ChatRequest, ChatResponse};

/// Outcome of a cache lookup.
pub enum CacheLookup {
    /// Served from cache; no provider call is needed.
    Hit(ChatResponse),
    /// Not cached. `Some(key)` if the fresh response should be stored under
    /// it, `None` if the request is not cacheable at all.
    Miss(Option<CacheKey>),
}

/// Combines a [`ResponseCache`] with the [`CacheKeyStrategy`] that decides
/// what may be cached.
pub struct ResponseCaching {
    cache: Arc<dyn ResponseCache>,
    keys: Arc<dyn CacheKeyStrategy>,
}

impl ResponseCaching {
    /// Creates the stage from its storage and key strategy.
    pub fn new(cache: Arc<dyn ResponseCache>, keys: Arc<dyn CacheKeyStrategy>) -> Self {
        Self { cache, keys }
    }

    /// Looks `req` up in the cache.
    pub async fn lookup(&self, ctx: &RequestContext, req: &ChatRequest) -> CacheLookup {
        let Some(key) = self.keys.key_for(req, &ctx.client, ctx.cache_preference) else {
            return CacheLookup::Miss(None);
        };
        match self.cache.get(&key).await {
            Some(resp) => CacheLookup::Hit(resp),
            None => CacheLookup::Miss(Some(key)),
        }
    }

    /// Stores a freshly fetched response under `key`.
    pub async fn store(&self, key: CacheKey, resp: &ChatResponse) {
        self.cache.put(key, resp.clone()).await;
    }
}
