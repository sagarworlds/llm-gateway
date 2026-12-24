//! Response-cache stage: lookup before the provider call, store after it,
//! and single-flight coalescing of identical requests that arrive together.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures::channel::oneshot;

use crate::pipeline::RequestContext;
use crate::traits::{CacheKeyStrategy, ResponseCache};
use crate::types::{CacheKey, ChatRequest, ChatResponse};

/// Outcome of a cache lookup.
pub enum CacheLookup {
    /// Served from the cache; no provider call is needed.
    Hit(ChatResponse),
    /// Served from an identical request that was already being fetched; no
    /// provider call is needed either.
    Coalesced(ChatResponse),
    /// Nobody else is fetching this response: the caller should, then pass
    /// the [`Flight`] to [`ResponseCaching::complete`] to store the result and
    /// release the requests waiting on it. Dropping the flight (an error, a
    /// timeout, a cancelled request) releases them too.
    Lead(Flight),
    /// Not coordinated. `Some(key)` if a fresh response should be stored under
    /// it; `None` if the request is not cacheable at all.
    Miss(Option<CacheKey>),
}

/// Requests currently being fetched, with the callers waiting for each.
#[derive(Default)]
struct InFlight {
    waiting: Mutex<HashMap<CacheKey, Vec<oneshot::Sender<Option<ChatResponse>>>>>,
}

impl InFlight {
    /// Ends the fetch of `key`, handing `outcome` to everyone waiting
    /// (`None` means the fetch produced nothing, so they must fetch for
    /// themselves).
    fn release(&self, key: &CacheKey, outcome: Option<ChatResponse>) {
        let waiters = self
            .waiting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key)
            .unwrap_or_default();
        for waiter in waiters {
            // A waiter whose request was cancelled has simply gone away.
            let _ = waiter.send(outcome.clone());
        }
    }
}

/// The right (and duty) to fetch one response on behalf of everyone asking
/// for it at the same time.
pub struct Flight {
    key: CacheKey,
    inflight: Arc<InFlight>,
    completed: bool,
}

impl Drop for Flight {
    fn drop(&mut self) {
        if !self.completed {
            // The fetch failed or its request was dropped: never leave
            // waiters hanging; they will fetch for themselves.
            self.inflight.release(&self.key, None);
        }
    }
}

/// Combines a [`ResponseCache`] with the [`CacheKeyStrategy`] that decides
/// what may be cached.
///
/// Identical cacheable requests that arrive while one is already being
/// fetched wait for that fetch instead of each calling the provider (a "cache
/// stampede"), so a burst of N identical requests costs one provider call.
pub struct ResponseCaching {
    cache: Arc<dyn ResponseCache>,
    keys: Arc<dyn CacheKeyStrategy>,
    inflight: Arc<InFlight>,
}

impl ResponseCaching {
    /// Creates the stage from its storage and key strategy.
    pub fn new(cache: Arc<dyn ResponseCache>, keys: Arc<dyn CacheKeyStrategy>) -> Self {
        Self {
            cache,
            keys,
            inflight: Arc::new(InFlight::default()),
        }
    }

    /// Looks `req` up in the cache, joining a fetch already under way for the
    /// same key if there is one.
    pub async fn lookup(&self, ctx: &RequestContext, req: &ChatRequest) -> CacheLookup {
        let Some(key) = self.keys.key_for(req, &ctx.client, ctx.cache_preference) else {
            return CacheLookup::Miss(None);
        };
        if let Some(resp) = self.cache.get(&key).await {
            return CacheLookup::Hit(resp);
        }

        // Become the leader for this key, or wait behind the current one. The
        // registration is a single locked step so exactly one caller leads.
        let follower = {
            let mut waiting = self
                .inflight
                .waiting
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match waiting.get_mut(&key) {
                Some(waiters) => {
                    let (tx, rx) = oneshot::channel();
                    waiters.push(tx);
                    Some(rx)
                }
                None => {
                    waiting.insert(key, Vec::new());
                    None
                }
            }
        };

        if let Some(rx) = follower {
            return match rx.await {
                Ok(Some(resp)) => CacheLookup::Coalesced(resp),
                // The leader failed or was cancelled: fetch it ourselves.
                Ok(None) | Err(_) => CacheLookup::Miss(Some(key)),
            };
        }

        // A fetch that finished between our first look and becoming leader
        // will have stored its result; check once more rather than repeat it.
        if let Some(resp) = self.cache.get(&key).await {
            self.inflight.release(&key, Some(resp.clone()));
            return CacheLookup::Hit(resp);
        }
        CacheLookup::Lead(Flight {
            key,
            inflight: self.inflight.clone(),
            completed: false,
        })
    }

    /// Stores a freshly fetched response under `key`.
    pub async fn store(&self, key: CacheKey, resp: &ChatResponse) {
        self.cache.put(key, resp.clone()).await;
    }

    /// Finishes a [`Flight`]: stores the response, then hands it to everyone
    /// who was waiting. Storing comes first so a request arriving a moment
    /// later finds it in the cache.
    pub async fn complete(&self, mut flight: Flight, resp: &ChatResponse) {
        self.cache.put(flight.key, resp.clone()).await;
        flight.completed = true;
        self.inflight.release(&flight.key, Some(resp.clone()));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use futures::FutureExt;

    use super::*;
    use crate::types::{CachePreference, ClientId, Message, Role};

    #[derive(Default)]
    struct MapCache(Mutex<HashMap<CacheKey, ChatResponse>>);
    #[async_trait]
    impl ResponseCache for MapCache {
        async fn get(&self, key: &CacheKey) -> Option<ChatResponse> {
            self.0.lock().unwrap().get(key).cloned()
        }
        async fn put(&self, key: CacheKey, resp: ChatResponse) {
            self.0.lock().unwrap().insert(key, resp);
        }
    }

    /// Keys on the first message; "uncacheable" opts out.
    struct FirstMessageKey;
    impl CacheKeyStrategy for FirstMessageKey {
        fn key_for(&self, req: &ChatRequest, _: &ClientId, _: CachePreference) -> Option<CacheKey> {
            let text = &req.messages[0].content;
            (text != "uncacheable").then(|| {
                let mut key = [0u8; 32];
                for (i, b) in text.bytes().take(32).enumerate() {
                    key[i] = b;
                }
                CacheKey(key)
            })
        }
    }

    fn stage() -> ResponseCaching {
        ResponseCaching::new(Arc::new(MapCache::default()), Arc::new(FirstMessageKey))
    }

    fn ctx() -> RequestContext {
        RequestContext {
            request_id: "r".into(),
            client: ClientId("c".into()),
            cache_preference: CachePreference::Default,
        }
    }

    fn request(text: &str) -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: vec![Message {
                role: Role::User,
                content: text.into(),
            }],
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    fn response(content: &str) -> ChatResponse {
        ChatResponse {
            id: "1".into(),
            model: "m".into(),
            provider: "p".into(),
            content: content.into(),
            finish_reason: Some("stop".into()),
            usage: None,
        }
    }

    fn lead(lookup: CacheLookup) -> Flight {
        match lookup {
            CacheLookup::Lead(flight) => flight,
            _ => panic!("expected to lead"),
        }
    }

    #[tokio::test]
    async fn waiters_receive_the_leaders_response() {
        let stage = stage();
        let (c, r) = (ctx(), request("q"));
        let flight = lead(stage.lookup(&c, &r).await);

        // Three identical requests arrive while the leader is still fetching.
        let mut followers: Vec<_> = (0..3).map(|_| Box::pin(stage.lookup(&c, &r))).collect();
        for f in &mut followers {
            assert!(f.as_mut().now_or_never().is_none(), "they must wait");
        }

        stage.complete(flight, &response("answer")).await;

        for f in followers {
            match f.await {
                CacheLookup::Coalesced(resp) => assert_eq!(resp.content, "answer"),
                _ => panic!("expected the leader's response"),
            }
        }
        // And later arrivals simply hit the cache.
        assert!(matches!(
            stage.lookup(&ctx(), &request("q")).await,
            CacheLookup::Hit(_)
        ));
    }

    #[tokio::test]
    async fn a_dropped_flight_releases_waiters_to_fetch_for_themselves() {
        let stage = stage();
        let (c, r) = (ctx(), request("q"));
        let flight = lead(stage.lookup(&c, &r).await);
        let mut follower = Box::pin(stage.lookup(&c, &r));
        assert!(follower.as_mut().now_or_never().is_none());

        drop(flight); // the leader's request failed or timed out

        assert!(matches!(follower.await, CacheLookup::Miss(Some(_))));
        // The key is free again: the next request leads.
        assert!(matches!(
            stage.lookup(&ctx(), &request("q")).await,
            CacheLookup::Lead(_)
        ));
    }

    #[tokio::test]
    async fn different_requests_do_not_wait_for_each_other() {
        let stage = stage();
        let _a = lead(stage.lookup(&ctx(), &request("a")).await);
        assert!(matches!(
            stage.lookup(&ctx(), &request("b")).await,
            CacheLookup::Lead(_)
        ));
    }

    #[tokio::test]
    async fn uncacheable_requests_are_not_coordinated() {
        let stage = stage();
        for _ in 0..2 {
            assert!(matches!(
                stage.lookup(&ctx(), &request("uncacheable")).await,
                CacheLookup::Miss(None)
            ));
        }
    }

    #[tokio::test]
    async fn a_waiter_whose_request_is_cancelled_does_not_disturb_the_others() {
        let stage = stage();
        let (c, r) = (ctx(), request("q"));
        let flight = lead(stage.lookup(&c, &r).await);
        let mut cancelled = Box::pin(stage.lookup(&c, &r));
        assert!(cancelled.as_mut().now_or_never().is_none());
        let mut patient = Box::pin(stage.lookup(&c, &r));
        assert!(patient.as_mut().now_or_never().is_none());

        drop(cancelled);
        stage.complete(flight, &response("answer")).await;

        assert!(matches!(patient.await, CacheLookup::Coalesced(r) if r.content == "answer"));
    }
}
