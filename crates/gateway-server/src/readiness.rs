//! `GET /ready`: whether the gateway can usefully take traffic right now.
//!
//! `/health` only says the process is alive (liveness). Readiness is what a
//! load balancer should consult: it fails while a dependency the gateway needs
//! is broken, and once shutdown has begun, so traffic moves away before the
//! listener closes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Map, Value};

/// Longest a single check may take by default; a hung dependency must not
/// hang probes.
const DEFAULT_CHECK_TIMEOUT: Duration = Duration::from_secs(2);

/// A dependency whose health decides readiness (for example the usage database).
#[async_trait]
pub trait ReadinessCheck: Send + Sync {
    /// Short stable name, shown in the report.
    fn name(&self) -> &str;

    /// Checks the dependency.
    ///
    /// # Errors
    /// A description of what is wrong.
    async fn check(&self) -> Result<(), String>;
}

/// Readiness state shared between the probe route and the shutdown sequence.
#[derive(Clone)]
pub struct Readiness {
    shutting_down: Arc<AtomicBool>,
    checks: Arc<Vec<Arc<dyn ReadinessCheck>>>,
    check_timeout: Duration,
}

/// The outcome of one readiness probe.
#[derive(Debug, PartialEq)]
pub struct ReadinessReport {
    pub shutting_down: bool,
    /// `(check name, result)` in registration order.
    pub checks: Vec<(String, Result<(), String>)>,
}

impl ReadinessReport {
    /// Ready only if shutdown has not begun and every check passed.
    pub fn is_ready(&self) -> bool {
        !self.shutting_down && self.checks.iter().all(|(_, result)| result.is_ok())
    }

    fn status_label(&self) -> &'static str {
        if self.shutting_down {
            "shutting_down"
        } else if self.is_ready() {
            "ready"
        } else {
            "not_ready"
        }
    }

    /// The JSON body of the probe response.
    pub fn to_json(&self) -> Value {
        let checks: Map<String, Value> = self
            .checks
            .iter()
            .map(|(name, result)| {
                let value = match result {
                    Ok(()) => "ok".to_owned(),
                    Err(reason) => format!("error: {reason}"),
                };
                (name.clone(), Value::String(value))
            })
            .collect();
        json!({ "status": self.status_label(), "checks": checks })
    }
}

impl Readiness {
    /// Creates readiness state over `checks`.
    pub fn new(checks: Vec<Arc<dyn ReadinessCheck>>) -> Self {
        Self {
            shutting_down: Arc::new(AtomicBool::new(false)),
            checks: Arc::new(checks),
            check_timeout: DEFAULT_CHECK_TIMEOUT,
        }
    }

    /// Changes how long any one check may take before it counts as failed.
    pub fn with_check_timeout(mut self, timeout: Duration) -> Self {
        self.check_timeout = timeout;
        self
    }

    /// From now on the gateway reports not ready.
    pub fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    /// Runs every check (concurrently, each bounded by a timeout).
    pub async fn report(&self) -> ReadinessReport {
        let timeout = self.check_timeout;
        let results = futures::future::join_all(self.checks.iter().map(|check| async move {
            let result = match tokio::time::timeout(timeout, check.check()).await {
                Ok(result) => result,
                Err(_) => Err(format!("timed out after {timeout:?}")),
            };
            (check.name().to_owned(), result)
        }))
        .await;
        ReadinessReport {
            shutting_down: self.shutting_down.load(Ordering::SeqCst),
            checks: results,
        }
    }
}

/// Builds the `/ready` route.
pub fn routes(readiness: Readiness) -> Router {
    Router::new()
        .route("/ready", get(ready))
        .with_state(readiness)
}

async fn ready(State(readiness): State<Readiness>) -> (StatusCode, Json<Value>) {
    let report = readiness.report().await;
    if !report.is_ready() {
        // Probes poll, so this repeats while the problem lasts; that is the
        // signal an operator wants in the log.
        tracing::warn!(status = report.status_label(), "readiness probe failed");
    }
    let status = if report.is_ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(report.to_json()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(&'static str, Result<(), &'static str>);
    #[async_trait]
    impl ReadinessCheck for Fixed {
        fn name(&self) -> &str {
            self.0
        }
        async fn check(&self) -> Result<(), String> {
            self.1.map_err(str::to_owned)
        }
    }

    struct Hangs;
    #[async_trait]
    impl ReadinessCheck for Hangs {
        fn name(&self) -> &str {
            "stuck"
        }
        async fn check(&self) -> Result<(), String> {
            std::future::pending().await
        }
    }

    fn readiness(checks: Vec<Arc<dyn ReadinessCheck>>) -> Readiness {
        Readiness::new(checks)
    }

    #[tokio::test]
    async fn with_no_checks_the_gateway_is_ready() {
        let report = readiness(vec![]).report().await;
        assert!(report.is_ready());
        assert_eq!(report.to_json(), json!({ "status": "ready", "checks": {} }));
    }

    #[tokio::test]
    async fn every_check_must_pass() {
        let ok = readiness(vec![Arc::new(Fixed("db", Ok(())))])
            .report()
            .await;
        assert_eq!(ok.to_json()["checks"]["db"], "ok");
        assert!(ok.is_ready());

        let bad = readiness(vec![
            Arc::new(Fixed("db", Err("disk full"))),
            Arc::new(Fixed("other", Ok(()))),
        ])
        .report()
        .await;
        assert!(!bad.is_ready());
        let body = bad.to_json();
        assert_eq!(body["status"], "not_ready");
        assert_eq!(body["checks"]["db"], "error: disk full");
        assert_eq!(body["checks"]["other"], "ok");
    }

    #[tokio::test]
    async fn shutdown_makes_the_gateway_not_ready_even_if_checks_pass() {
        let r = readiness(vec![Arc::new(Fixed("db", Ok(())))]);
        assert!(r.report().await.is_ready());
        r.begin_shutdown();
        let report = r.report().await;
        assert!(!report.is_ready());
        assert_eq!(report.to_json()["status"], "shutting_down");
    }

    #[tokio::test]
    async fn a_hung_check_fails_instead_of_hanging_the_probe() {
        let report = readiness(vec![Arc::new(Hangs)])
            .with_check_timeout(Duration::from_millis(50))
            .report()
            .await;
        assert!(!report.is_ready());
        let message = report.to_json()["checks"]["stuck"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(message.starts_with("error: timed out"), "{message}");
    }

    #[tokio::test]
    async fn the_route_answers_200_when_ready_and_503_otherwise() {
        let (status, Json(body)) =
            ready(State(readiness(vec![Arc::new(Fixed("db", Ok(())))]))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ready");

        let (status, Json(body)) =
            ready(State(readiness(vec![Arc::new(Fixed("db", Err("locked")))]))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["checks"]["db"], "error: locked");

        let draining = readiness(vec![]);
        draining.begin_shutdown();
        let (status, Json(body)) = ready(State(draining)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "shutting_down");
    }

    #[tokio::test]
    async fn state_is_shared_between_clones() {
        let r = readiness(vec![]);
        let other = r.clone();
        other.begin_shutdown();
        assert!(!r.report().await.is_ready());
    }
}
