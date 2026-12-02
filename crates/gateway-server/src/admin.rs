//! Admin endpoints. Protected by a dedicated key, separate from client keys.

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{HeaderMap, Uri};
use axum::routing::get;
use axum::{Json, Router};
use chrono::{DateTime, NaiveDate, Utc};
use gateway_core::{Authenticator, GatewayError, UsageQuery, UsageReader, UsageTotals};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api_error::ApiError;
use crate::routes::bearer_token;

/// Dependencies of the admin routes.
#[derive(Clone)]
pub struct AdminState {
    /// Accepts only the admin key.
    pub auth: Arc<dyn Authenticator>,
    pub usage: Arc<dyn UsageReader>,
}

/// Builds the `/admin/*` routes.
pub fn routes(state: AdminState) -> Router {
    Router::new()
        .route("/admin/usage", get(usage_report))
        .with_state(state)
}

/// Raw query string of `GET /admin/usage`. Empty values count as absent, so
/// `?client=&from=&to=` is the unfiltered report.
#[derive(Debug, Deserialize, Default)]
pub struct UsageParams {
    client: Option<String>,
    from: Option<String>,
    to: Option<String>,
}

async fn usage_report(
    State(state): State<AdminState>,
    headers: HeaderMap,
    // The raw URI, not a `Query` extractor: extractors run before the handler
    // body, so a malformed query would be answered (as plain text) before the
    // caller is authenticated.
    uri: Uri,
) -> Result<Json<Value>, ApiError> {
    state
        .auth
        .authenticate(bearer_token(&headers))
        .map_err(|err| {
            tracing::warn!(error = %err, "admin authentication failed");
            GatewayError::from(err)
        })?;

    let query = params_from_uri(&uri)
        .and_then(|params| parse_query(&params))
        .map_err(|err| {
            tracing::warn!(error = %err, "invalid admin usage query");
            err
        })?;
    let totals = state.usage.totals(&query).await.map_err(|err| {
        tracing::error!(error = %err, "usage report failed");
        GatewayError::from(err)
    })?;
    Ok(Json(report_json(&totals)))
}

/// Decodes the query string of `uri` into [`UsageParams`].
///
/// # Errors
/// [`GatewayError::BadRequest`] when the query string is malformed (for
/// example a repeated key or an unknown parameter type).
pub fn params_from_uri(uri: &Uri) -> Result<UsageParams, GatewayError> {
    Query::<UsageParams>::try_from_uri(uri)
        .map(|Query(params)| params)
        .map_err(|err| GatewayError::BadRequest(format!("invalid query string: {err}")))
}

/// Validates query parameters into a [`UsageQuery`].
///
/// # Errors
/// [`GatewayError::BadRequest`] for an unparseable timestamp or an empty range.
pub fn parse_query(params: &UsageParams) -> Result<UsageQuery, GatewayError> {
    let from = parse_time("from", params.from.as_deref())?;
    let to = parse_time("to", params.to.as_deref())?;
    if let (Some(from), Some(to)) = (from, to) {
        if from >= to {
            return Err(GatewayError::BadRequest(
                "`from` must be before `to`".into(),
            ));
        }
    }
    Ok(UsageQuery {
        client: non_empty(params.client.as_deref()).map(str::to_owned),
        from,
        to,
    })
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

/// Accepts an RFC 3339 timestamp or a bare `YYYY-MM-DD` (midnight UTC).
fn parse_time(name: &str, value: Option<&str>) -> Result<Option<DateTime<Utc>>, GatewayError> {
    let Some(value) = non_empty(value) else {
        return Ok(None);
    };
    if let Ok(t) = DateTime::parse_from_rfc3339(value) {
        return Ok(Some(t.with_timezone(&Utc)));
    }
    if let Ok(date) = NaiveDate::parse_from_str(value, "%Y-%m-%d") {
        if let Some(midnight) = date.and_hms_opt(0, 0, 0) {
            return Ok(Some(midnight.and_utc()));
        }
    }
    Err(GatewayError::BadRequest(format!(
        "`{name}` must be an RFC 3339 timestamp or YYYY-MM-DD, got `{value}`"
    )))
}

/// Encodes totals as `{"totals": [...]}`.
pub fn report_json(totals: &[UsageTotals]) -> Value {
    let rows: Vec<Value> = totals
        .iter()
        .map(|t| {
            json!({
                "client": t.client,
                "provider": t.provider,
                "model": t.model,
                "requests": t.requests,
                "prompt_tokens": t.prompt_tokens,
                "completion_tokens": t.completion_tokens,
                "total_tokens": t.prompt_tokens + t.completion_tokens,
                "cost_usd": t.cost_usd,
                "cache_hits": t.cache_hits,
            })
        })
        .collect();
    json!({ "totals": rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_query_strings_are_bad_requests() {
        let uri: Uri = "/admin/usage?client=a&client=b".parse().unwrap();
        assert!(matches!(
            params_from_uri(&uri),
            Err(GatewayError::BadRequest(_))
        ));
        let ok: Uri = "/admin/usage?client=a&from=2025-01-01".parse().unwrap();
        let params = params_from_uri(&ok).unwrap();
        assert_eq!(params.client.as_deref(), Some("a"));
        let none: Uri = "/admin/usage".parse().unwrap();
        assert!(params_from_uri(&none).unwrap().client.is_none());
    }

    fn params(client: &str, from: &str, to: &str) -> UsageParams {
        UsageParams {
            client: Some(client.into()),
            from: Some(from.into()),
            to: Some(to.into()),
        }
    }

    #[test]
    fn empty_params_mean_unfiltered() {
        let query = parse_query(&params("", "", "")).unwrap();
        assert_eq!(query, UsageQuery::default());
        assert_eq!(parse_query(&UsageParams::default()).unwrap(), query);
    }

    #[test]
    fn parses_rfc3339_and_dates() {
        let query = parse_query(&params("app", "2026-01-02", "2026-01-03T12:00:00+02:00")).unwrap();
        assert_eq!(query.client.as_deref(), Some("app"));
        assert_eq!(
            query.from.unwrap().to_rfc3339(),
            "2026-01-02T00:00:00+00:00"
        );
        assert_eq!(query.to.unwrap().to_rfc3339(), "2026-01-03T10:00:00+00:00");
    }

    #[test]
    fn rejects_bad_or_inverted_ranges() {
        for p in [
            params("", "yesterday", ""),
            params("", "2026-02-01", "2026-01-01"),
            params("", "2026-01-01", "2026-01-01"),
        ] {
            assert!(matches!(parse_query(&p), Err(GatewayError::BadRequest(_))));
        }
    }

    #[test]
    fn report_includes_total_tokens() {
        let totals = [UsageTotals {
            client: "a".into(),
            provider: "p".into(),
            model: "m".into(),
            requests: 2,
            prompt_tokens: 10,
            completion_tokens: 4,
            cost_usd: 0.25,
            cache_hits: 0,
        }];
        let v = report_json(&totals);
        assert_eq!(v["totals"][0]["total_tokens"], 14);
        assert_eq!(v["totals"][0]["requests"], 2);
    }
}
