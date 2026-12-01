//! Per-client token-bucket rate limiting on top of `governor`.

use std::collections::HashMap;
use std::num::NonZeroU32;

use gateway_core::{ClientId, RateLimited, RateLimiter};
use governor::clock::{Clock, DefaultClock};
use governor::{DefaultDirectRateLimiter, Quota};

/// A client's allowance: a steady refill rate plus a burst capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientLimit {
    pub requests_per_minute: NonZeroU32,
    /// Requests admitted back-to-back from a full bucket.
    pub burst: NonZeroU32,
}

/// Token bucket per client, built once from config.
///
/// Clients are a fixed set (from config), so each gets its own direct
/// limiter and quota; this also lets clients have different limits, which a
/// single keyed limiter (one quota for all keys) could not express. Clients
/// with no configured limit are always admitted.
pub struct GovernorRateLimiter {
    limiters: HashMap<String, DefaultDirectRateLimiter>,
    clock: DefaultClock,
}

impl GovernorRateLimiter {
    /// Creates a limiter for each `(client id, limit)` pair.
    pub fn new(limits: impl IntoIterator<Item = (String, ClientLimit)>) -> Self {
        let limiters = limits
            .into_iter()
            .map(|(client, limit)| {
                let quota = Quota::per_minute(limit.requests_per_minute).allow_burst(limit.burst);
                (client, governor::RateLimiter::direct(quota))
            })
            .collect();
        Self {
            limiters,
            clock: DefaultClock::default(),
        }
    }
}

impl RateLimiter for GovernorRateLimiter {
    fn check(&self, client: &ClientId) -> Result<(), RateLimited> {
        let Some(limiter) = self.limiters.get(&client.0) else {
            return Ok(());
        };
        limiter.check().map_err(|not_until| RateLimited {
            // Time until the bucket holds one token again.
            retry_after: not_until.wait_time_from(self.clock.now()),
        })
    }
}

/// Convenience for tests and callers that only have plain numbers.
impl ClientLimit {
    /// Returns `None` if either number is zero (an unusable limit).
    pub fn new(requests_per_minute: u32, burst: u32) -> Option<Self> {
        Some(Self {
            requests_per_minute: NonZeroU32::new(requests_per_minute)?,
            burst: NonZeroU32::new(burst)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn client(id: &str) -> ClientId {
        ClientId(id.into())
    }

    fn limiter(rpm: u32, burst: u32) -> GovernorRateLimiter {
        GovernorRateLimiter::new([("a".to_owned(), ClientLimit::new(rpm, burst).unwrap())])
    }

    #[test]
    fn admits_the_burst_then_rejects_with_a_wait_time() {
        // 1 request/minute so nothing refills during the test.
        let limiter = limiter(1, 3);
        for i in 0..3 {
            assert!(limiter.check(&client("a")).is_ok(), "request {i}");
        }
        let err = limiter.check(&client("a")).unwrap_err();
        assert!(err.retry_after > Duration::ZERO);
        assert!(
            err.retry_after <= Duration::from_secs(60),
            "{:?}",
            err.retry_after
        );
    }

    #[test]
    fn clients_have_independent_buckets() {
        let limiter = GovernorRateLimiter::new([
            ("a".to_owned(), ClientLimit::new(1, 1).unwrap()),
            ("b".to_owned(), ClientLimit::new(1, 1).unwrap()),
        ]);
        assert!(limiter.check(&client("a")).is_ok());
        assert!(limiter.check(&client("a")).is_err());
        assert!(limiter.check(&client("b")).is_ok());
    }

    #[test]
    fn clients_without_a_limit_are_never_limited() {
        let limiter = limiter(1, 1);
        for _ in 0..100 {
            assert!(limiter.check(&client("unlimited")).is_ok());
        }
    }

    #[test]
    fn tokens_refill_over_time() {
        // 6000/min = one token per 10ms.
        let limiter = limiter(6000, 1);
        assert!(limiter.check(&client("a")).is_ok());
        assert!(limiter.check(&client("a")).is_err());
        std::thread::sleep(Duration::from_millis(60));
        assert!(limiter.check(&client("a")).is_ok());
    }

    #[test]
    fn zero_limits_are_rejected() {
        assert!(ClientLimit::new(0, 5).is_none());
        assert!(ClientLimit::new(5, 0).is_none());
    }
}
