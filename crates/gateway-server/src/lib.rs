//! HTTP layer of the gateway: config loading, routing and wire formats.
//!
//! Concrete pipeline stages are constructed only in `main.rs`.

pub mod admin;
pub mod api_error;
pub mod catalog;
pub mod config;
pub mod middleware;
pub mod routes;
pub mod sse;

pub use admin::AdminState;
pub use catalog::ModelCatalog;
pub use middleware::HttpSettings;
pub use routes::router;
