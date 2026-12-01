//! API-key authentication against a fixed key → client table.

use gateway_core::{AuthError, Authenticator, ClientId};

/// Authenticates bearer tokens against keys loaded from config/env at startup.
pub struct StaticKeyAuthenticator {
    entries: Vec<(String, ClientId)>,
}

impl StaticKeyAuthenticator {
    /// Creates an authenticator from `(api_key, client)` pairs.
    pub fn new(entries: Vec<(String, ClientId)>) -> Self {
        Self { entries }
    }
}

impl Authenticator for StaticKeyAuthenticator {
    fn authenticate(&self, bearer_token: Option<&str>) -> Result<ClientId, AuthError> {
        let token = bearer_token.ok_or(AuthError::InvalidKey)?;
        // Every entry is compared (no early exit) with a constant-time
        // comparison so response timing does not reveal which key prefix matched.
        let mut found = None;
        for (key, client) in &self.entries {
            if constant_time_eq(key.as_bytes(), token.as_bytes()) {
                found = Some(client.clone());
            }
        }
        found.ok_or(AuthError::InvalidKey)
    }
}

/// Compares two byte strings without short-circuiting on the first difference.
/// The length check may leak the key length, which is acceptable here.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth() -> StaticKeyAuthenticator {
        StaticKeyAuthenticator::new(vec![
            ("key-a".into(), ClientId("a".into())),
            ("key-b".into(), ClientId("b".into())),
        ])
    }

    #[test]
    fn accepts_known_keys() {
        assert_eq!(auth().authenticate(Some("key-b")), Ok(ClientId("b".into())));
    }

    #[test]
    fn rejects_unknown_missing_and_prefix_keys() {
        assert_eq!(auth().authenticate(None), Err(AuthError::InvalidKey));
        assert_eq!(
            auth().authenticate(Some("nope")),
            Err(AuthError::InvalidKey)
        );
        assert_eq!(
            auth().authenticate(Some("key-")),
            Err(AuthError::InvalidKey)
        );
        assert_eq!(auth().authenticate(Some("")), Err(AuthError::InvalidKey));
    }
}
