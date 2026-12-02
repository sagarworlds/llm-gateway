//! In-process response cache backed by `moka`.

use std::time::Duration;

use async_trait::async_trait;
use gateway_core::{CacheKey, ChatResponse, ResponseCache};
use moka::future::Cache;

/// Longest time-to-live the cache accepts: 10 years. `moka` panics above 1000
/// years, so configuration is validated against this much lower, documented
/// bound and [`MokaResponseCache::new`] clamps to it as a safety net.
pub const MAX_TTL: Duration = Duration::from_secs(10 * 365 * 24 * 60 * 60);

/// Bounded cache with a per-entry time-to-live, safe for concurrent use.
///
/// Entries are evicted when the capacity is exceeded (least recently/
/// frequently used first) or when their TTL elapses.
pub struct MokaResponseCache {
    inner: Cache<CacheKey, ChatResponse>,
}

impl MokaResponseCache {
    /// Creates a cache holding at most `max_entries` responses for `ttl` each.
    ///
    /// A `ttl` above [`MAX_TTL`] is clamped to it rather than panicking.
    pub fn new(max_entries: u64, ttl: Duration) -> Self {
        Self {
            inner: Cache::builder()
                .max_capacity(max_entries)
                .time_to_live(ttl.min(MAX_TTL))
                .build(),
        }
    }
}

#[async_trait]
impl ResponseCache for MokaResponseCache {
    async fn get(&self, key: &CacheKey) -> Option<ChatResponse> {
        self.inner.get(key).await
    }

    async fn put(&self, key: CacheKey, resp: ChatResponse) {
        self.inner.insert(key, resp).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(content: &str) -> ChatResponse {
        ChatResponse {
            id: "id".into(),
            model: "m".into(),
            provider: "p".into(),
            content: content.into(),
            finish_reason: Some("stop".into()),
            usage: None,
        }
    }

    #[tokio::test]
    async fn returns_what_was_stored() {
        let cache = MokaResponseCache::new(10, Duration::from_secs(60));
        let key = CacheKey([7; 32]);
        assert!(cache.get(&key).await.is_none());
        cache.put(key, response("hello")).await;
        assert_eq!(cache.get(&key).await.unwrap().content, "hello");
        assert!(cache.get(&CacheKey([8; 32])).await.is_none());
    }

    #[tokio::test]
    async fn entries_expire_after_the_ttl() {
        let cache = MokaResponseCache::new(10, Duration::from_millis(50));
        let key = CacheKey([1; 32]);
        cache.put(key, response("short-lived")).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(cache.get(&key).await.is_none());
    }

    #[tokio::test]
    async fn an_oversized_ttl_is_clamped_instead_of_panicking() {
        // moka panics for time_to_live above 1000 years.
        let cache = MokaResponseCache::new(10, Duration::MAX);
        let key = CacheKey([2; 32]);
        cache.put(key, response("kept")).await;
        assert_eq!(cache.get(&key).await.unwrap().content, "kept");
    }
}
