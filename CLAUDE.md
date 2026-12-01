# CLAUDE.md — LLM Gateway

Rust workspace for a self-hosted, OpenAI-compatible LLM gateway. The full spec is in `docs/SPEC.md` — read it before starting any phase.

## Workflow
- Build one phase from `docs/SPEC.md` §8 at a time. One phase = one branch = one PR.
- **Branch first**, before any code change, from `main`. Branch names start with `SP/`:
  - `SP/feature/<short-name>` (e.g. `SP/feature/phase-1-passthrough`)
  - `SP/bugfix/<short-name>`
- Commit messages: imperative, concise. **Do not add a `Co-Authored-By` trailer** to commits.
- Before every commit run and fix:
  ```
  cargo fmt --all
  cargo clippy --all-targets -- -D warnings
  cargo test --workspace
  ```
- A phase is done only when its "Done when" criteria in the spec are covered by passing tests.

## Architecture rules (SOLID)
- `gateway-core` contains domain types and traits only — no `axum`, `reqwest`, `sqlx` or other I/O crates.
- Every stage (provider, router, rate limiter, redactor, cache, pricing, usage sink) sits behind a trait in core and is used as `Arc<dyn Trait>`.
- Concrete types are constructed only in `gateway-server/src/main.rs` (composition root).
- Add behaviour by adding a new trait impl, not by editing the pipeline or existing impls.
- Keep traits narrow; split a trait rather than add methods some implementors won't use.
- Small, focused functions; prefer pure functions for transformation logic (redaction, cache keys, pricing, request translation).

## Error handling
- Use `thiserror` enums; never `unwrap()`/`expect()` outside tests and startup in `main`.
- Each trait has its own narrow error type converting into `GatewayError`.
- Log each error once, with context (`request_id`, `client`, `provider`, `model`), at the point it is converted — no silent failures.
- Errors returned to clients use the OpenAI error JSON shape and the status mapping in the spec §6.
- Usage-recording failures are logged at `warn` and must not fail the user's request.

## Documentation
- `///` doc comments on every public type, trait, function and method: purpose, parameters, return value, and an `# Errors` section where it returns `Result`.
- Inline comments explain *why* (business rules, tricky streaming/buffer logic, pricing maths), not *what*.
- Keep `README.md` quick start up to date when behaviour or config changes.

## Testing
- No real provider API calls in tests; use `wiremock` with JSON fixtures in `tests/fixtures/`.
- Unit tests live next to the code (`#[cfg(test)]`); end-to-end tests in the workspace `tests/` directory.

## Secrets
- API keys are read from environment variables named in config (`api_key_env`). Never commit keys, `.env` files or `gateway.db`.
