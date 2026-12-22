//! The model list served by `GET /v1/models`.

use serde_json::{json, Value};

/// `owned_by` value for names defined by a routing rule rather than a provider.
const GATEWAY_OWNER: &str = "gateway";

/// One entry of the model list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    pub owned_by: String,
}

/// The concrete model names a client can discover.
///
/// Built from config: every provider `models` entry and every routing-rule
/// `model` that is an exact name. Globs (`gpt-*`) cannot be enumerated, so
/// they are not listed (requests for matching names still work); to make a
/// model discoverable, name it exactly. A routing rule wins over a provider
/// entry of the same name, since it decides where the request really goes.
#[derive(Debug, Clone, Default)]
pub struct ModelCatalog {
    entries: Vec<ModelEntry>,
}

impl ModelCatalog {
    /// Builds the catalog from `(provider name, its models globs)` pairs and
    /// the `model` patterns of the routing rules.
    pub fn build<'a>(
        providers: impl IntoIterator<Item = (&'a str, &'a [String])>,
        rule_models: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut entries: Vec<ModelEntry> = Vec::new();
        let mut add = |id: &str, owner: &str| {
            if !is_exact_name(id) || entries.iter().any(|e| e.id == id) {
                return;
            }
            entries.push(ModelEntry {
                id: id.to_owned(),
                owned_by: owner.to_owned(),
            });
        };
        for rule_model in rule_models {
            add(rule_model, GATEWAY_OWNER);
        }
        for (provider, models) in providers {
            for model in models {
                add(model, provider);
            }
        }
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        Self { entries }
    }

    /// All entries, sorted by id.
    pub fn entries(&self) -> &[ModelEntry] {
        &self.entries
    }
}

/// A pattern that names exactly one model (no wildcard).
fn is_exact_name(pattern: &str) -> bool {
    !pattern.trim().is_empty() && !pattern.contains('*')
}

/// The OpenAI `list` object for the given entries.
pub fn list_json<'a>(entries: impl IntoIterator<Item = &'a ModelEntry>) -> Value {
    let data: Vec<Value> = entries
        .into_iter()
        .map(|e| {
            json!({
                "id": e.id,
                "object": "model",
                // The gateway does not track when models were released.
                "created": 0,
                "owned_by": e.owned_by,
            })
        })
        .collect();
    json!({ "object": "list", "data": data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn ids(catalog: &ModelCatalog) -> Vec<(&str, &str)> {
        catalog
            .entries()
            .iter()
            .map(|e| (e.id.as_str(), e.owned_by.as_str()))
            .collect()
    }

    #[test]
    fn lists_exact_names_and_skips_globs() {
        let openai = models(&["gpt-4o-mini", "gpt-*"]);
        let anthropic = models(&["claude-*"]);
        let catalog = ModelCatalog::build(
            [("openai", &openai[..]), ("anthropic", &anthropic[..])],
            ["fast", "claude-*"],
        );
        assert_eq!(
            ids(&catalog),
            [("fast", "gateway"), ("gpt-4o-mini", "openai")]
        );
    }

    #[test]
    fn rules_win_over_provider_entries_and_duplicates_collapse() {
        let a = models(&["shared", "only-a"]);
        let b = models(&["shared", "only-a"]);
        let catalog = ModelCatalog::build([("a", &a[..]), ("b", &b[..])], ["shared", "shared"]);
        assert_eq!(
            ids(&catalog),
            [("only-a", "a"), ("shared", "gateway")],
            "first provider wins ties; the rule wins over providers"
        );
    }

    #[test]
    fn output_is_sorted_and_ignores_blank_names() {
        let p = models(&["zeta", "alpha", " "]);
        let catalog = ModelCatalog::build([("p", &p[..])], [""]);
        assert_eq!(ids(&catalog), [("alpha", "p"), ("zeta", "p")]);
    }

    #[test]
    fn empty_catalog_is_an_empty_list() {
        let v = list_json(ModelCatalog::default().entries());
        assert_eq!(v, json!({ "object": "list", "data": [] }));
    }

    #[test]
    fn entries_use_the_openai_model_shape() {
        let p = models(&["m1"]);
        let catalog = ModelCatalog::build([("prov", &p[..])], []);
        let v = list_json(catalog.entries());
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "m1");
        assert_eq!(v["data"][0]["object"], "model");
        assert_eq!(v["data"][0]["owned_by"], "prov");
        assert!(v["data"][0]["created"].is_u64());
    }
}
