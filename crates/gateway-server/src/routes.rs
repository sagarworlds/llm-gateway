//! HTTP routes.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue};
use axum::middleware;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gateway_core::{
    CachePreference, CacheStatus, ChatRequest, Gateway, GatewayError, GatewayOutput, RequestContext,
};
use serde_json::json;

use crate::admin::AdminState;
use crate::api_error::ApiError;
use crate::catalog::{list_json, ModelCatalog};
use crate::metrics::MetricsState;
use crate::middleware::{enforce_timeout, request_context, HttpSettings, RequestId};
use crate::readiness::Readiness;
use crate::sse::{response_to_json, to_sse_events, SseOptions};

/// Request header (`on|off`) overriding the cache policy; also the response
/// header (`hit|miss`) reporting what happened.
const CACHE_HEADER: HeaderName = HeaderName::from_static("x-gateway-cache");

/// Response header naming the provider that produced the response.
const PROVIDER_HEADER: HeaderName = HeaderName::from_static("x-gateway-provider");

/// Builds the application router around a fully composed [`Gateway`].
///
/// `/admin/*` routes exist only when `admin` is `Some`.
///
/// Every route gets a request id, a logging span and an access-log line, and
/// is subject to the overall request timeout (`settings`).
pub fn router(parts: RouterParts) -> Router {
    let RouterParts {
        gateway,
        admin,
        settings,
        catalog,
        metrics,
        readiness,
    } = parts;
    let mut app = Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .with_state(ChatState {
            gateway,
            settings,
            catalog: Arc::new(catalog),
        });
    if let Some(admin) = admin {
        app = app.merge(crate::admin::routes(admin));
    }
    app = app.merge(crate::readiness::routes(readiness));
    if let Some(metrics) = &metrics {
        app = app.merge(crate::metrics::routes(metrics.clone()));
    }
    // Layers added last are outermost: the request context wraps the timeout,
    // so even timed-out requests carry an id and are logged.
    let mut app = app
        .layer(middleware::from_fn_with_state(settings, enforce_timeout))
        .layer(middleware::from_fn(request_context));
    if let Some(metrics) = metrics {
        // Outermost of all, so it sees the final status of every request.
        app = app.layer(middleware::from_fn_with_state(
            metrics.metrics,
            crate::metrics::http_metrics,
        ));
    }
    app
}

/// Everything [`router`] needs to build the application.
pub struct RouterParts {
    pub gateway: Arc<Gateway>,
    /// `/admin/*` exists only when this is `Some`.
    pub admin: Option<AdminState>,
    pub settings: HttpSettings,
    pub catalog: ModelCatalog,
    /// `/metrics` and HTTP metrics exist only when this is `Some`.
    pub metrics: Option<MetricsState>,
    /// Backs `GET /ready`.
    pub readiness: Readiness,
}

/// State of the chat route.
#[derive(Clone)]
struct ChatState {
    gateway: Arc<Gateway>,
    settings: HttpSettings,
    catalog: Arc<ModelCatalog>,
}

/// `GET /v1/models`: the models this caller can use, as an OpenAI list.
///
/// Requires a gateway key (like OpenAI's own endpoint) and counts against the
/// caller's rate limit. Names the caller's `allowed_models` rule out are left
/// out, so clients never see models they cannot use.
async fn list_models(
    State(state): State<ChatState>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    let ctx = state
        .gateway
        .authenticate(&request_id, bearer_token(&headers))?;
    tracing::Span::current().record("client", ctx.client.0.as_str());
    let visible = state
        .catalog
        .entries()
        .iter()
        .filter(|entry| state.gateway.is_model_allowed(&ctx.client, &entry.id));
    Ok(Json(list_json(visible)))
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok" }))
}

/// `POST /v1/chat/completions`, streaming or not depending on `stream`.
///
/// The body is read and parsed by hand (not via `Bytes`/`Json<T>`) so that
/// oversized or malformed input produces the OpenAI error shape, and only
/// *after* authentication: unauthenticated callers always see 401 and can
/// never make the server buffer their body.
async fn chat_completions(
    State(state): State<ChatState>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ApiError> {
    let gateway = &state.gateway;
    let mut ctx = gateway.authenticate(&request_id, bearer_token(&headers))?;
    // Lets the access log and every later log line name the client.
    tracing::Span::current().record("client", ctx.client.0.as_str());

    ctx.cache_preference = cache_preference(&headers).map_err(|err| reject(&ctx, err))?;
    let body = read_body(&headers, body, state.settings.max_body_bytes)
        .await
        .map_err(|err| reject(&ctx, err))?;
    let request: ChatRequest = serde_json::from_slice(&body).map_err(|e| {
        reject(
            &ctx,
            GatewayError::BadRequest(format!("invalid request body: {e}")),
        )
    })?;

    let created = unix_now();
    let reply = gateway.handle(&ctx, &request).await?;
    let mut response = match reply.output {
        GatewayOutput::Complete(resp) => Json(response_to_json(&resp, created)).into_response(),
        GatewayOutput::Stream(stream) => {
            let options = SseOptions {
                created,
                idle_timeout: state.settings.stream_idle_timeout,
                request_id: ctx.request_id.clone(),
            };
            Sse::new(to_sse_events(stream, options))
                .keep_alive(KeepAlive::default())
                .into_response()
        }
    };
    if let Ok(provider) = HeaderValue::from_str(&reply.provider) {
        response.headers_mut().insert(PROVIDER_HEADER, provider);
    }
    if let Some(status) = reply.cache {
        response.headers_mut().insert(
            CACHE_HEADER,
            HeaderValue::from_static(match status {
                CacheStatus::Hit => "hit",
                CacheStatus::Miss => "miss",
            }),
        );
    }
    Ok(response)
}

/// Reads the request body, refusing anything over `limit` bytes.
///
/// A declared `Content-Length` over the limit is refused without reading a
/// byte; a body with no or a wrong length (chunked uploads) is cut off as soon
/// as it exceeds the limit while being read.
///
/// # Errors
/// [`GatewayError::PayloadTooLarge`] over the limit, [`GatewayError::BadRequest`]
/// if the body cannot be read.
async fn read_body(
    headers: &HeaderMap,
    body: Body,
    limit: usize,
) -> Result<axum::body::Bytes, GatewayError> {
    let too_large = || GatewayError::PayloadTooLarge { limit_bytes: limit };
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok());
    if declared.is_some_and(|len| len > limit) {
        return Err(too_large());
    }
    axum::body::to_bytes(body, limit).await.map_err(|e| {
        // `to_bytes` reports exceeding the limit and transport failures with
        // one error type; a length-limit error names itself in its source chain.
        if is_length_limit_error(&e) {
            too_large()
        } else {
            GatewayError::BadRequest(format!("could not read request body: {e}"))
        }
    })
}

/// Whether `error`, or anything it wraps, is the body-length-limit error.
fn is_length_limit_error(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(err) = current {
        if err.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        current = err.source();
    }
    false
}

/// Logs a request rejected by the HTTP layer (once, where it is created).
fn reject(ctx: &RequestContext, err: GatewayError) -> GatewayError {
    tracing::warn!(request_id = %ctx.request_id, client = %ctx.client.0, error = %err, "request rejected");
    err
}

/// Reads the per-request `X-Gateway-Cache: on|off` override.
///
/// # Errors
/// [`GatewayError::BadRequest`] for any other value, so a typo is not
/// silently treated as "default".
fn cache_preference(headers: &HeaderMap) -> Result<CachePreference, GatewayError> {
    let Some(value) = headers.get(CACHE_HEADER) else {
        return Ok(CachePreference::Default);
    };
    match value
        .to_str()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Ok("on") => Ok(CachePreference::On),
        Ok("off") => Ok(CachePreference::Off),
        _ => Err(GatewayError::BadRequest(
            "`X-Gateway-Cache` must be `on` or `off`".into(),
        )),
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
    use super::*;

    fn headers(value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, HeaderValue::from_str(value).unwrap());
        h
    }

    fn headers_with_length(len: usize) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
        h
    }

    #[tokio::test]
    async fn read_body_accepts_bodies_within_the_limit() {
        let body = read_body(&headers_with_length(5), Body::from("hello"), 5)
            .await
            .unwrap();
        assert_eq!(&body[..], b"hello");
    }

    #[tokio::test]
    async fn read_body_refuses_a_declared_length_over_the_limit_unread() {
        // The body itself is tiny; only the declared length is over.
        let err = read_body(&headers_with_length(1000), Body::from("x"), 10)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            GatewayError::PayloadTooLarge { limit_bytes: 10 }
        ));
    }

    #[tokio::test]
    async fn read_body_cuts_off_undeclared_bodies_at_the_limit() {
        // No Content-Length (as with chunked uploads): caught while reading.
        let err = read_body(&HeaderMap::new(), Body::from(vec![0u8; 100]), 10)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            GatewayError::PayloadTooLarge { limit_bytes: 10 }
        ));
    }

    #[tokio::test]
    async fn read_body_reports_transport_failures_as_bad_requests() {
        let broken = Body::from_stream(futures::stream::iter(vec![Err::<Vec<u8>, _>(
            std::io::Error::other("connection reset"),
        )]));
        let err = read_body(&HeaderMap::new(), broken, 10).await.unwrap_err();
        assert!(matches!(err, GatewayError::BadRequest(_)), "{err:?}");
    }

    #[test]
    fn extracts_bearer_token() {
        assert_eq!(bearer_token(&headers("Bearer abc")), Some("abc"));
        assert_eq!(bearer_token(&headers("bearer abc")), Some("abc"));
    }

    fn cache_headers(value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(CACHE_HEADER, HeaderValue::from_str(value).unwrap());
        h
    }

    #[test]
    fn parses_cache_preference() {
        assert_eq!(
            cache_preference(&HeaderMap::new()).unwrap(),
            CachePreference::Default
        );
        assert_eq!(
            cache_preference(&cache_headers("on")).unwrap(),
            CachePreference::On
        );
        assert_eq!(
            cache_preference(&cache_headers(" OFF ")).unwrap(),
            CachePreference::Off
        );
        assert!(cache_preference(&cache_headers("maybe")).is_err());
    }

    #[test]
    fn rejects_other_schemes_and_empty_tokens() {
        assert_eq!(bearer_token(&headers("Basic abc")), None);
        assert_eq!(bearer_token(&headers("Bearer ")), None);
        assert_eq!(bearer_token(&headers("Bearer")), None);
        assert_eq!(bearer_token(&HeaderMap::new()), None);
    }
}
