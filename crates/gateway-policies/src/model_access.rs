//! Per-client model allowlists.

use std::collections::HashMap;

use gateway_core::glob::glob_match;
use gateway_core::{ClientId, ModelPolicy};

/// Lets each client use only the models matching its configured globs.
///
/// A client with no entry is unrestricted, so configs without
/// `allowed_models` behave exactly as before. Patterns are matched against the
/// model name as requested (an alias such as `fast` or a concrete name).
pub struct ClientModelAllowlist {
    allowed: HashMap<String, Vec<String>>,
}

impl ClientModelAllowlist {
    /// Creates the policy from `(client id, allowed model globs)` pairs.
    pub fn new(entries: impl IntoIterator<Item = (String, Vec<String>)>) -> Self {
        Self {
            allowed: entries.into_iter().collect(),
        }
    }
}

impl ModelPolicy for ClientModelAllowlist {
    fn allows(&self, client: &ClientId, model: &str) -> bool {
        match self.allowed.get(&client.0) {
            Some(patterns) => patterns.iter().any(|p| glob_match(p, model)),
            None => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client(id: &str) -> ClientId {
        ClientId(id.into())
    }

    fn policy() -> ClientModelAllowlist {
        ClientModelAllowlist::new([(
            "restricted".to_owned(),
            vec!["gpt-4o-mini".to_owned(), "claude-*".to_owned()],
        )])
    }

    #[test]
    fn restricted_clients_may_use_only_matching_models() {
        let p = policy();
        assert!(p.allows(&client("restricted"), "gpt-4o-mini"));
        assert!(p.allows(&client("restricted"), "claude-3-5-haiku"));
        assert!(!p.allows(&client("restricted"), "gpt-4o"));
        assert!(!p.allows(&client("restricted"), "gpt-4o-mini-2024"));
        assert!(!p.allows(&client("restricted"), ""));
    }

    #[test]
    fn clients_without_a_list_are_unrestricted() {
        let p = policy();
        assert!(p.allows(&client("anyone"), "literally-any-model"));
    }
}
