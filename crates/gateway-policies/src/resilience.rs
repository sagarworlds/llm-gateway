//! Retry backoff and the provider circuit breaker.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use gateway_core::{ProviderError, ProviderHealth, RetryPolicy};

/// Cap on the doubling exponent, so the multiplier cannot overflow.
const MAX_BACKOFF_DOUBLINGS: u32 = 16;

/// Spread applied to computed delays so that many requests that failed
/// together do not all retry at the same instant (±25%).
const JITTER_SPREAD: f64 = 0.25;

/// Retries with exponentially growing, jittered pauses, and honours the
/// upstream's `Retry-After` when it is reasonable.
pub struct ExponentialBackoff {
    max_retries: u32,
    base: Duration,
    /// Longest pause ever taken, and the longest `Retry-After` obeyed. An
    /// upstream asking for more is not worth waiting for within one request.
    max_wait: Duration,
}

impl ExponentialBackoff {
    /// Creates a policy making at most `max_retries` repeat attempts, pausing
    /// `base`, `2 * base`, `4 * base`, ... up to `max_wait`.
    pub fn new(max_retries: u32, base: Duration, max_wait: Duration) -> Self {
        Self {
            max_retries,
            base,
            max_wait,
        }
    }

    /// How long to pause before the next attempt, or `None` to give up.
    /// `jitter` is a number in `[0, 1)`; it is a parameter so the arithmetic
    /// can be tested exactly.
    fn delay(&self, retries_so_far: u32, err: &ProviderError, jitter: f64) -> Option<Duration> {
        if retries_so_far >= self.max_retries {
            return None;
        }
        if let Some(asked) = err.retry_after {
            // The upstream knows best, unless it wants longer than we can spare.
            return (asked <= self.max_wait).then_some(asked);
        }
        let doublings = retries_so_far.min(MAX_BACKOFF_DOUBLINGS);
        let exponential = self
            .base
            .saturating_mul(1u32 << doublings)
            .min(self.max_wait);
        let factor = 1.0 - JITTER_SPREAD + 2.0 * JITTER_SPREAD * jitter;
        Some(exponential.mul_f64(factor).min(self.max_wait))
    }
}

#[async_trait]
impl RetryPolicy for ExponentialBackoff {
    async fn backoff(&self, retries_so_far: u32, err: &ProviderError) -> bool {
        match self.delay(retries_so_far, err, fastrand::f64()) {
            Some(pause) => {
                tokio::time::sleep(pause).await;
                true
            }
            None => false,
        }
    }
}

/// Supplies the current time; replaceable so tests need not sleep.
type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// Where one provider stands.
#[derive(Debug, Clone, Copy)]
enum Circuit {
    /// Healthy; counts consecutive failures.
    Closed { failures: u32 },
    /// Known down since `since`; calls are refused until the cool-down ends.
    Open { since: Instant },
    /// Cool-down over; one trial call is out since `probe_since`.
    HalfOpen { probe_since: Instant },
}

/// Opens a provider's circuit after `threshold` consecutive failures and
/// refuses calls to it for `cooldown`, then lets a single trial call through:
/// success closes the circuit, failure reopens it.
///
/// A trial call that never reports back (its request was cancelled) does not
/// block the provider forever: after another `cooldown` a new trial is allowed.
pub struct ConsecutiveFailureBreaker {
    threshold: u32,
    cooldown: Duration,
    clock: Clock,
    circuits: Mutex<HashMap<String, Circuit>>,
}

impl ConsecutiveFailureBreaker {
    /// Creates a breaker that opens after `threshold` consecutive failures.
    pub fn new(threshold: u32, cooldown: Duration) -> Self {
        Self::with_clock(threshold, cooldown, Arc::new(Instant::now))
    }

    /// Like [`Self::new`] with an explicit clock, for tests.
    pub fn with_clock(threshold: u32, cooldown: Duration, clock: Clock) -> Self {
        Self {
            threshold: threshold.max(1),
            cooldown,
            clock,
            circuits: Mutex::new(HashMap::new()),
        }
    }

    /// Whether `provider`'s circuit is currently open or on trial (that is,
    /// not simply healthy). Read-only: unlike `try_acquire` it never starts a
    /// trial request, so it is safe to call from monitoring.
    pub fn is_open(&self, provider: &str) -> bool {
        let circuits = self.circuits.lock().unwrap_or_else(PoisonError::into_inner);
        matches!(
            circuits.get(provider),
            Some(Circuit::Open { .. } | Circuit::HalfOpen { .. })
        )
    }

    fn with_circuit<R>(&self, provider: &str, f: impl FnOnce(&mut Circuit) -> R) -> R {
        // A poisoned lock only means another thread panicked mid-update of a
        // plain value; carrying on with the data is safe here.
        let mut circuits = self.circuits.lock().unwrap_or_else(PoisonError::into_inner);
        let circuit = circuits
            .entry(provider.to_owned())
            .or_insert(Circuit::Closed { failures: 0 });
        f(circuit)
    }
}

impl ProviderHealth for ConsecutiveFailureBreaker {
    fn try_acquire(&self, provider: &str) -> bool {
        let now = (self.clock)();
        self.with_circuit(provider, |circuit| match *circuit {
            Circuit::Closed { .. } => true,
            Circuit::Open { since } if now.duration_since(since) >= self.cooldown => {
                *circuit = Circuit::HalfOpen { probe_since: now };
                tracing::info!(provider, "circuit half-open: sending a trial request");
                true
            }
            Circuit::HalfOpen { probe_since }
                if now.duration_since(probe_since) >= self.cooldown =>
            {
                // The earlier trial never reported back; try again.
                *circuit = Circuit::HalfOpen { probe_since: now };
                true
            }
            Circuit::Open { .. } | Circuit::HalfOpen { .. } => false,
        })
    }

    fn record_success(&self, provider: &str) {
        self.with_circuit(provider, |circuit| {
            if !matches!(circuit, Circuit::Closed { .. }) {
                tracing::info!(provider, "circuit closed: provider recovered");
            }
            *circuit = Circuit::Closed { failures: 0 };
        });
    }

    fn record_failure(&self, provider: &str) {
        let now = (self.clock)();
        self.with_circuit(provider, |circuit| match *circuit {
            Circuit::Closed { failures } if failures + 1 >= self.threshold => {
                tracing::warn!(
                    provider,
                    failures = failures + 1,
                    cooldown_secs = self.cooldown.as_secs(),
                    "circuit opened: provider is failing, skipping it while others are available"
                );
                *circuit = Circuit::Open { since: now };
            }
            Circuit::Closed { failures } => {
                *circuit = Circuit::Closed {
                    failures: failures + 1,
                }
            }
            Circuit::HalfOpen { .. } => {
                tracing::warn!(provider, "circuit reopened: the trial request failed");
                *circuit = Circuit::Open { since: now };
            }
            // Already open; the cool-down keeps running from when it opened.
            Circuit::Open { .. } => {}
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure(retry_after: Option<Duration>) -> ProviderError {
        ProviderError {
            provider: "p".into(),
            status: Some(503),
            message: "down".into(),
            detail: None,
            retryable: true,
            retry_after,
        }
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    // ---- backoff ----

    #[test]
    fn delays_double_up_to_the_cap() {
        let policy = ExponentialBackoff::new(10, Duration::from_millis(100), secs(1));
        let at = |n: u32| policy.delay(n, &failure(None), 0.5).unwrap();
        // jitter 0.5 leaves the nominal value untouched.
        assert_eq!(at(0), Duration::from_millis(100));
        assert_eq!(at(1), Duration::from_millis(200));
        assert_eq!(at(2), Duration::from_millis(400));
        assert_eq!(at(3), Duration::from_millis(800));
        assert_eq!(at(4), secs(1), "capped");
        assert_eq!(at(9), secs(1));
    }

    #[test]
    fn jitter_stays_within_a_quarter_either_way() {
        let policy = ExponentialBackoff::new(3, Duration::from_millis(100), secs(10));
        let low = policy.delay(0, &failure(None), 0.0).unwrap();
        let high = policy.delay(0, &failure(None), 0.999_999).unwrap();
        assert_eq!(low, Duration::from_millis(75));
        assert!(high > Duration::from_millis(124) && high <= Duration::from_millis(125));
    }

    #[test]
    fn the_upstream_retry_after_wins_when_it_is_reasonable() {
        let policy = ExponentialBackoff::new(2, Duration::from_millis(100), secs(5));
        assert_eq!(policy.delay(0, &failure(Some(secs(2))), 0.1), Some(secs(2)));
        assert_eq!(policy.delay(0, &failure(Some(secs(5))), 0.1), Some(secs(5)));
        assert_eq!(
            policy.delay(0, &failure(Some(Duration::ZERO)), 0.1),
            Some(Duration::ZERO)
        );
        // Longer than we are willing to wait: give up instead of stalling.
        assert_eq!(policy.delay(0, &failure(Some(secs(30))), 0.1), None);
    }

    #[test]
    fn retries_stop_at_the_configured_limit() {
        let policy = ExponentialBackoff::new(2, Duration::from_millis(1), secs(1));
        assert!(policy.delay(1, &failure(None), 0.5).is_some());
        assert!(policy.delay(2, &failure(None), 0.5).is_none());
        let none = ExponentialBackoff::new(0, Duration::from_millis(1), secs(1));
        assert!(none.delay(0, &failure(None), 0.5).is_none());
    }

    #[tokio::test]
    async fn backoff_waits_then_says_to_retry() {
        let policy = ExponentialBackoff::new(1, Duration::from_millis(30), secs(1));
        let started = Instant::now();
        assert!(policy.backoff(0, &failure(None)).await);
        assert!(
            started.elapsed() >= Duration::from_millis(20),
            "it really paused"
        );
        assert!(
            !policy.backoff(1, &failure(None)).await,
            "out of retries: no wait"
        );
    }

    // ---- circuit breaker ----

    /// A breaker on a clock the test controls.
    fn breaker(threshold: u32) -> (ConsecutiveFailureBreaker, Arc<Mutex<Instant>>) {
        let now = Arc::new(Mutex::new(Instant::now()));
        let clock = {
            let now = now.clone();
            Arc::new(move || *now.lock().unwrap()) as Clock
        };
        (
            ConsecutiveFailureBreaker::with_clock(threshold, secs(30), clock),
            now,
        )
    }

    fn advance(now: &Mutex<Instant>, by: Duration) {
        *now.lock().unwrap() += by;
    }

    #[test]
    fn opens_after_consecutive_failures_only() {
        let (b, _) = breaker(3);
        b.record_failure("p");
        b.record_failure("p");
        assert!(b.try_acquire("p"), "two failures is below the threshold");
        b.record_success("p"); // a success resets the count
        b.record_failure("p");
        b.record_failure("p");
        assert!(b.try_acquire("p"));
        b.record_failure("p");
        assert!(!b.try_acquire("p"), "third consecutive failure opens it");
    }

    #[test]
    fn stays_open_for_the_cooldown_then_allows_one_trial() {
        let (b, now) = breaker(1);
        b.record_failure("p");
        assert!(!b.try_acquire("p"));
        advance(&now, secs(29));
        assert!(!b.try_acquire("p"), "still cooling down");
        advance(&now, secs(1));
        assert!(b.try_acquire("p"), "the trial");
        assert!(!b.try_acquire("p"), "only one trial at a time");
    }

    #[test]
    fn a_successful_trial_closes_the_circuit() {
        let (b, now) = breaker(1);
        b.record_failure("p");
        advance(&now, secs(30));
        assert!(b.try_acquire("p"));
        b.record_success("p");
        assert!(
            b.try_acquire("p") && b.try_acquire("p"),
            "open to everyone again"
        );
    }

    #[test]
    fn a_failed_trial_reopens_it_for_a_full_cooldown() {
        let (b, now) = breaker(1);
        b.record_failure("p");
        advance(&now, secs(30));
        assert!(b.try_acquire("p"));
        b.record_failure("p");
        assert!(!b.try_acquire("p"));
        advance(&now, secs(29));
        assert!(!b.try_acquire("p"));
        advance(&now, secs(1));
        assert!(b.try_acquire("p"));
    }

    #[test]
    fn a_trial_that_never_reports_does_not_block_the_provider_forever() {
        let (b, now) = breaker(1);
        b.record_failure("p");
        advance(&now, secs(30));
        assert!(b.try_acquire("p")); // trial starts... and its request is cancelled
        assert!(!b.try_acquire("p"));
        advance(&now, secs(30));
        assert!(b.try_acquire("p"), "a new trial after another cooldown");
    }

    #[test]
    fn is_open_reports_state_without_starting_a_trial() {
        let (b, now) = breaker(1);
        assert!(!b.is_open("p"), "unknown providers are healthy");
        b.record_failure("p");
        assert!(b.is_open("p"));
        advance(&now, secs(30));
        // Looking must not hand out the one trial request.
        assert!(b.is_open("p"));
        assert!(b.is_open("p"));
        assert!(b.try_acquire("p"), "the trial is still available");
        b.record_success("p");
        assert!(!b.is_open("p"));
    }

    #[test]
    fn providers_are_tracked_independently() {
        let (b, _) = breaker(1);
        b.record_failure("a");
        assert!(!b.try_acquire("a"));
        assert!(b.try_acquire("b"));
    }
}
