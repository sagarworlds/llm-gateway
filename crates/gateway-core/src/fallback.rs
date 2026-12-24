//! Rules for ordered fallback across providers.

use futures::StreamExt;

use crate::error::{GatewayError, ProviderError};
use crate::traits::LlmProvider;
use crate::types::{ChatRequest, ChatStream};

/// Chooses the error to report once the candidate chain has ended without a
/// success. `failures` holds one error per provider tried, in order.
///
/// * One non-retryable failure (the preferred provider rejected the request,
///   and nothing else was tried): pass it through as
///   [`GatewayError::ProviderRejected`] so the client sees the real reason.
/// * Anything else: [`GatewayError::AllProvidersFailed`] listing every
///   attempt. A rejection that follows earlier transient failures is not
///   passed through on its own, because a fallback provider may reject a
///   request (say, an unknown model name) that the preferred one would have
///   served, and blaming the client would hide the real outage.
pub fn final_error(mut failures: Vec<ProviderError>) -> GatewayError {
    if failures.len() == 1 && !failures[0].retryable {
        if let Some(only) = failures.pop() {
            return GatewayError::ProviderRejected(only);
        }
    }
    GatewayError::AllProvidersFailed(failures)
}

/// Starts a stream and waits for its first item before committing to it.
///
/// A stream can only be replaced by another provider before the first chunk
/// reaches the client (spec §9), so failures that arrive as the very first
/// item are reported here, where the caller can still fall back. The first
/// item is put back in front of the rest.
///
/// # Errors
/// The provider's error if the stream cannot start or its first item is an error.
pub async fn open_stream(
    provider: &dyn LlmProvider,
    req: &ChatRequest,
) -> Result<ChatStream, ProviderError> {
    let mut stream = provider.stream(req).await?;
    match stream.next().await {
        Some(Ok(first)) => Ok(Box::pin(
            futures::stream::once(async move { Ok(first) }).chain(stream),
        )),
        Some(Err(err)) => Err(err),
        None => Ok(Box::pin(futures::stream::empty())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure(retryable: bool) -> ProviderError {
        ProviderError {
            retry_after: None,
            provider: "p".into(),
            status: Some(if retryable { 503 } else { 400 }),
            message: "boom".into(),
            retryable,
            detail: None,
        }
    }

    #[test]
    fn a_lone_non_retryable_failure_is_passed_through() {
        assert!(matches!(
            final_error(vec![failure(false)]),
            GatewayError::ProviderRejected(e) if e.status == Some(400)
        ));
    }

    #[test]
    fn transient_failures_are_listed_together() {
        match final_error(vec![failure(true), failure(true)]) {
            GatewayError::AllProvidersFailed(errors) => assert_eq!(errors.len(), 2),
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            final_error(vec![failure(true)]),
            GatewayError::AllProvidersFailed(e) if e.len() == 1
        ));
    }

    #[test]
    fn a_rejection_after_a_transient_failure_is_not_blamed_on_the_client() {
        match final_error(vec![failure(true), failure(false)]) {
            GatewayError::AllProvidersFailed(errors) => assert_eq!(errors.len(), 2),
            other => panic!("unexpected {other:?}"),
        }
    }
}
