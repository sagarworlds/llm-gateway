//! HTTP layer of the gateway: config loading, routing and wire formats.
//!
//! Concrete pipeline stages are constructed only in `main.rs`.

pub mod api_error;
pub mod config;
pub mod routes;
pub mod sse;

pub use routes::router;
