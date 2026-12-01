//! Cache key derivation and the deterministic-only caching policy.

use gateway_core::{CacheKey, CacheKeyStrategy, CachePreference, ChatRequest, ClientId};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

/// Parameters that never change the generated text, so they must not split
/// the cache: `stream_options` only shapes streaming output, and `user` is an
/// end-user label for provider abuse tracking.
const IGNORED_PARAMS: [&str; 2] = ["stream_options", "user"];

/// Derives SHA-256 keys over client, model, normalized messages and params.
///
/// The key includes the client so one client can never be served another's
/// cached answer.
pub struct Sha256KeyStrategy {
    only_deterministic: bool,
}

impl Sha256KeyStrategy {
    /// With `only_deterministic`, requests are cacheable only at
    /// `temperature == 0` unless the client opts in via
    /// [`CachePreference::On`]; otherwise every non-streaming request is.
    pub fn new(only_deterministic: bool) -> Self {
        Self { only_deterministic }
    }

    fn is_cacheable(&self, req: &ChatRequest, preference: CachePreference) -> bool {
        match preference {
            CachePreference::Off => false,
            CachePreference::On => !req.stream,
            CachePreference::Default => {
                // An unset temperature means the provider default (> 0), which
                // is not deterministic.
                !req.stream && (!self.only_deterministic || req.temperature == Some(0.0))
            }
        }
    }
}

impl CacheKeyStrategy for Sha256KeyStrategy {
    fn key_for(
        &self,
        req: &ChatRequest,
        client: &ClientId,
        preference: CachePreference,
    ) -> Option<CacheKey> {
        self.is_cacheable(req, preference)
            .then(|| hash(&canonical_form(req, client)))
    }
}

fn hash(canonical: &str) -> CacheKey {
    CacheKey(Sha256::digest(canonical.as_bytes()).into())
}

/// Deterministic JSON text of everything that influences the response.
///
/// Pure so it can be tested directly. Object keys are sorted at every level
/// so the client's field order does not matter.
fn canonical_form(req: &ChatRequest, client: &ClientId) -> String {
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": normalize_text(&m.content) }))
        .collect();
    let extra: Map<String, Value> = req
        .extra
        .iter()
        .filter(|(k, _)| !IGNORED_PARAMS.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let value = json!({
        "client": client.0,
        "model": req.model,
        "messages": messages,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "extra": extra,
    });
    sort_keys(&value).to_string()
}

/// Makes trivially different spellings of a message share a key: Windows
/// line endings and surrounding whitespace never change the prompt's meaning.
fn normalize_text(text: &str) -> String {
    text.replace("\r\n", "\n").trim().to_owned()
}

/// Rebuilds `value` with every object's keys in sorted order.
fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sort_keys(&map[k])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use gateway_core::{Message, Role};

    use super::*;

    fn client(id: &str) -> ClientId {
        ClientId(id.into())
    }

    fn request(content: &str, temperature: Option<f32>) -> ChatRequest {
        ChatRequest {
            model: "gpt-4o-mini".into(),
            messages: vec![Message {
                role: Role::User,
                content: content.into(),
            }],
            temperature,
            max_tokens: None,
            stream: false,
            extra: Map::new(),
        }
    }

    fn key(strategy: &Sha256KeyStrategy, req: &ChatRequest) -> Option<CacheKey> {
        strategy.key_for(req, &client("a"), CachePreference::Default)
    }

    #[test]
    fn identical_requests_share_a_key() {
        let s = Sha256KeyStrategy::new(true);
        let k = key(&s, &request("hi", Some(0.0)));
        assert!(k.is_some());
        assert_eq!(k, key(&s, &request("hi", Some(0.0))));
    }

    #[test]
    fn anything_that_changes_the_answer_changes_the_key() {
        let s = Sha256KeyStrategy::new(true);
        let base = request("hi", Some(0.0));
        let base_key = key(&s, &base);

        let mut other_model = base.clone();
        other_model.model = "gpt-4o".into();
        let mut other_tokens = base.clone();
        other_tokens.max_tokens = Some(5);
        let mut other_param = base.clone();
        other_param.extra.insert("seed".into(), json!(1));

        for changed in [
            other_model,
            other_tokens,
            other_param,
            request("bye", Some(0.0)),
        ] {
            assert_ne!(base_key, key(&s, &changed));
        }
        assert_ne!(
            base_key,
            s.key_for(&base, &client("b"), CachePreference::Default)
        );
    }

    #[test]
    fn whitespace_and_line_endings_are_normalized() {
        let s = Sha256KeyStrategy::new(true);
        assert_eq!(
            key(&s, &request("a\nb", Some(0.0))),
            key(&s, &request("  a\r\nb \n", Some(0.0)))
        );
    }

    #[test]
    fn extra_param_order_and_ignored_params_do_not_matter() {
        let s = Sha256KeyStrategy::new(true);
        let mut a = request("hi", Some(0.0));
        a.extra.insert("stop".into(), json!({ "x": 1, "y": 2 }));
        a.extra.insert("top_p".into(), json!(0.5));
        let mut b = request("hi", Some(0.0));
        b.extra.insert("top_p".into(), json!(0.5));
        b.extra.insert("stop".into(), json!({ "y": 2, "x": 1 }));
        b.extra.insert("user".into(), json!("end-user-7"));
        b.extra
            .insert("stream_options".into(), json!({ "include_usage": true }));
        assert_eq!(key(&s, &a), key(&s, &b));
    }

    #[test]
    fn deterministic_policy_requires_zero_temperature() {
        let s = Sha256KeyStrategy::new(true);
        assert!(key(&s, &request("hi", Some(0.0))).is_some());
        assert!(key(&s, &request("hi", Some(0.7))).is_none());
        assert!(key(&s, &request("hi", None)).is_none());

        let everything = Sha256KeyStrategy::new(false);
        assert!(key(&everything, &request("hi", Some(0.7))).is_some());
    }

    #[test]
    fn preference_overrides_the_policy() {
        let s = Sha256KeyStrategy::new(true);
        let hot = request("hi", Some(0.9));
        assert!(s.key_for(&hot, &client("a"), CachePreference::On).is_some());
        let cold = request("hi", Some(0.0));
        assert!(s
            .key_for(&cold, &client("a"), CachePreference::Off)
            .is_none());
    }

    #[test]
    fn streams_are_never_cacheable() {
        let s = Sha256KeyStrategy::new(false);
        let mut req = request("hi", Some(0.0));
        req.stream = true;
        for pref in [CachePreference::Default, CachePreference::On] {
            assert!(s.key_for(&req, &client("a"), pref).is_none());
        }
    }
}
