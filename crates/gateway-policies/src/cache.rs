//! In-process response cache backed by `moka`.

use std::time::Duration;

use async_trait::async_trait;
use gateway_core::{CacheKey, ChatResponse, ResponseCache};
use moka::future::Cache;

/// Longest time-to-live the cache accepts: 10 years. `moka` panics above 1000
/// years, so configuration is validated against this much lower, documented
/// bound and [`MokaResponseCache::new`] clamps to it as a safety net.
pub const MAX_TTL: Duration = Duration::from_secs(10 * 365 * 24 * 60 * 60);

/// Fixed allowance per entry for the key, struct fields and map bookkeeping,
/// on top of the response text itself, when sizing entries in bytes.
const ENTRY_OVERHEAD_BYTES: usize = 256;

/// What bounds the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheCapacity {
    /// At most this many responses, however large.
    Entries(u64),
    /// At most roughly this many bytes of responses: a few large answers use
    /// up as much room as many small ones, so memory stays predictable.
    Bytes(u64),
}

/// Bounded cache with a per-entry time-to-live, safe for concurrent use.
///
/// Entries are evicted when the capacity is exceeded (least recently/
/// frequently used first) or when their TTL elapses.
pub struct MokaResponseCache {
    inner: Cache<CacheKey, ChatResponse>,
}

impl MokaResponseCache {
    /// Creates a cache bounded by `capacity`, holding each response for `ttl`.
    ///
    /// A `ttl` above [`MAX_TTL`] is clamped to it rather than panicking.
    pub fn new(capacity: CacheCapacity, ttl: Duration) -> Self {
        let builder = Cache::builder().time_to_live(ttl.min(MAX_TTL));
        let inner = match capacity {
            // Without a weigher every entry weighs 1, so capacity counts entries.
            CacheCapacity::Entries(max) => builder.max_capacity(max).build(),
            CacheCapacity::Bytes(max) => builder
                .max_capacity(max)
                .weigher(|_key: &CacheKey, resp: &ChatResponse| entry_weight(resp))
                .build(),
        };
        Self { inner }
    }
}

/// Approximate memory held by a cached response, in bytes.
fn entry_weight(resp: &ChatResponse) -> u32 {
    let text = resp.content.len()
        + resp.id.len()
        + resp.model.len()
        + resp.provider.len()
        + resp.finish_reason.as_deref().map_or(0, str::len);
    u32::try_from(text + ENTRY_OVERHEAD_BYTES).unwrap_or(u32::MAX)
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
        let cache = MokaResponseCache::new(CacheCapacity::Entries(10), Duration::from_secs(60));
        let key = CacheKey([7; 32]);
        assert!(cache.get(&key).await.is_none());
        cache.put(key, response("hello")).await;
        assert_eq!(cache.get(&key).await.unwrap().content, "hello");
        assert!(cache.get(&CacheKey([8; 32])).await.is_none());
    }

    #[tokio::test]
    async fn entries_expire_after_the_ttl() {
        let cache = MokaResponseCache::new(CacheCapacity::Entries(10), Duration::from_millis(50));
        let key = CacheKey([1; 32]);
        cache.put(key, response("short-lived")).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(cache.get(&key).await.is_none());
    }

    #[tokio::test]
    async fn an_oversized_ttl_is_clamped_instead_of_panicking() {
        // moka panics for time_to_live above 1000 years.
        let cache = MokaResponseCache::new(CacheCapacity::Entries(10), Duration::MAX);
        let key = CacheKey([2; 32]);
        cache.put(key, response("kept")).await;
        assert_eq!(cache.get(&key).await.unwrap().content, "kept");
    }

    fn key(n: u8) -> CacheKey {
        CacheKey([n; 32])
    }

    #[test]
    fn entries_weigh_their_text_plus_a_fixed_overhead() {
        let small = response("");
        let big = response(&"x".repeat(10_000));
        assert!(entry_weight(&small) >= ENTRY_OVERHEAD_BYTES as u32);
        assert_eq!(entry_weight(&big) - entry_weight(&small), 10_000);
        // Absurdly large text saturates instead of wrapping.
        assert!(u32::try_from(usize::MAX).is_err());
    }

    #[tokio::test]
    async fn a_byte_capacity_bounds_total_size_not_entry_count() {
        // Room for roughly three 1 KiB responses.
        let capacity = 3 * (1024 + ENTRY_OVERHEAD_BYTES as u64 + 16);
        let cache = MokaResponseCache::new(CacheCapacity::Bytes(capacity), Duration::from_secs(60));
        for n in 0..40u8 {
            cache.put(key(n), response(&"x".repeat(1024))).await;
            cache.inner.run_pending_tasks().await;
        }
        assert!(
            cache.inner.weighted_size() <= capacity,
            "holds {} bytes, limit {capacity}",
            cache.inner.weighted_size()
        );
        assert!(cache.inner.entry_count() < 40, "older entries were evicted");
    }

    #[tokio::test]
    async fn many_small_responses_fit_where_few_large_ones_would_not() {
        let cache = MokaResponseCache::new(CacheCapacity::Bytes(100_000), Duration::from_secs(60));
        for n in 0..100u8 {
            cache.put(key(n), response("tiny")).await;
        }
        cache.inner.run_pending_tasks().await;
        assert_eq!(
            cache.inner.entry_count(),
            100,
            "100 x ~270 bytes fits in 100 KB"
        );
    }

    #[tokio::test]
    async fn a_response_larger_than_the_whole_budget_is_not_kept_and_does_not_panic() {
        let cache = MokaResponseCache::new(CacheCapacity::Bytes(1_000), Duration::from_secs(60));
        cache.put(key(1), response(&"x".repeat(50_000))).await;
        cache.inner.run_pending_tasks().await;
        assert!(cache.get(&key(1)).await.is_none());
    }

    #[tokio::test]
    async fn an_entry_capacity_counts_entries_whatever_their_size() {
        let cache = MokaResponseCache::new(CacheCapacity::Entries(5), Duration::from_secs(60));
        for n in 0..50u8 {
            cache.put(key(n), response(&"x".repeat(5_000))).await;
            cache.inner.run_pending_tasks().await;
        }
        assert!(cache.inner.entry_count() <= 5);
    }
}
