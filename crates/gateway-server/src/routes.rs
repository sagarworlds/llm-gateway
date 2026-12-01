//! HTTP routes.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gateway_core::{ChatRequest, Gateway, GatewayError, GatewayOutput};
use serde_json::json;

use crate::admin::AdminState;
use crate::api_error::ApiError;
use crate::sse::{response_to_json, to_sse_events};

/// Builds the application router around a fully composed [`Gateway`].
///
/// `/admin/*` routes exist only when `admin` is `Some`.
pub fn router(gateway: Arc<Gateway>, admin: Option<AdminState>) -> Router {
    let mut app = Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(gateway);
    if let Some(admin) = admin {
        app = app.merge(crate::admin::routes(admin));
    }
    app
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok" }))
}

/// `POST /v1/chat/completions`, streaming or not depending on `stream`.
///
/// The body is parsed by hand (not via `Json<T>`) so malformed input produces
/// the OpenAI error shape, and only after authentication so unauthenticated
/// callers always see 401.
async fn chat_completions(
    State(gateway): State<Arc<Gateway>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request_id = uuid::Uuid::new_v4().to_string();
    let ctx = gateway.authenticate(&request_id, bearer_token(&headers))?;

    let request: ChatRequest = serde_json::from_slice(&body).map_err(|e| {
        let err = GatewayError::BadRequest(format!("invalid request body: {e}"));
        tracing::warn!(request_id = %ctx.request_id, client = %ctx.client.0, error = %err, "request rejected");
        err
    })?;

    let created = unix_now();
    match gateway.handle(&ctx, &request).await? {
        GatewayOutput::Complete(resp) => Ok(Json(response_to_json(&resp, created)).into_response()),
        GatewayOutput::Stream(stream) => Ok(Sse::new(to_sse_events(stream, created))
            .keep_alive(KeepAlive::default())
            .into_response()),
    }
}

/// Extracts the token from an `Authorization: Bearer <token>` header.
pub(crate) fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    // The scheme is case-insensitive (RFC 7235).
    scheme
        .eq_ignore_ascii_case("bearer")
        .then_some(token.trim())
        .filter(|t| !t.is_empty())
}

/// Seconds since the Unix epoch; 0 if the clock is before it (the field is
/// informational for clients, so a bad clock must not fail the request).
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    fn headers(value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, HeaderValue::from_str(value).unwrap());
        h
    }

    #[test]
    fn extracts_bearer_token() {
        assert_eq!(bearer_token(&headers("Bearer abc")), Some("abc"));
        assert_eq!(bearer_token(&headers("bearer abc")), Some("abc"));
    }

    #[test]
    fn rejects_other_schemes_and_empty_tokens() {
        assert_eq!(bearer_token(&headers("Basic abc")), None);
        assert_eq!(bearer_token(&headers("Bearer ")), None);
        assert_eq!(bearer_token(&headers("Bearer")), None);
        assert_eq!(bearer_token(&HeaderMap::new()), None);
    }
}
