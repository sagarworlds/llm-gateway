//! HTTP layer of the gateway: config loading, routing and wire formats.
//!
//! Concrete pipeline stages are constructed only in `main.rs`.

pub mod admin;
pub mod api_error;
pub mod catalog;
pub mod config;
pub mod metrics;
pub mod middleware;
pub mod readiness;
pub mod routes;
pub mod sse;
pub mod telemetry;

pub use admin::AdminState;
pub use catalog::ModelCatalog;
pub use metrics::{MetricsState, PrometheusMetrics};
pub use middleware::HttpSettings;
pub use readiness::{Readiness, ReadinessCheck};
pub use routes::{router, RouterParts};
