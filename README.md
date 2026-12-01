# LLM Gateway

A small, self-hosted, OpenAI-compatible proxy for LLM providers. Point an
OpenAI SDK's `base_url` at the gateway and keep your code unchanged. See
[`SPEC.md`](SPEC.md) for the design and the phased build plan.

**Status: Phase 1 (pass-through proxy).** OpenAI upstream only; streaming and
non-streaming; gateway API-key auth. Rate limiting, caching, usage metering,
PII redaction and other providers arrive in later phases.

## Quick start

```bash
cp config.example.toml config.toml        # edit clients/providers as needed

# Keys live in environment variables named by `api_key_env` in the config.
export GW_KEY_RESUME_TAILOR="choose-a-long-random-key"   # what clients present
export OPENAI_API_KEY="sk-..."                            # what the gateway presents upstream

cargo run --release -p gateway-server -- config.toml
```

The config path is the first argument, else `$GATEWAY_CONFIG`, else
`./config.toml`. Invalid config prints a clear error and exits non-zero.
Set `RUST_LOG=debug` for more logging.

```bash
curl localhost:8080/health

curl localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $GW_KEY_RESUME_TAILOR" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
```

Add `"stream": true` for server-sent events. With the OpenAI Python SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="<gateway key>")
```

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness probe, no auth. |
| `POST /v1/chat/completions` | OpenAI chat completions. Needs `Authorization: Bearer <gateway key>`. |

Errors use the OpenAI JSON shape (`{"error": {"message", "type", ...}}`):
401 `authentication_error`, 400 `invalid_request_error`, 404 `model_not_found`,
502 `upstream_error`, 500 `internal_error`.

## Development

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --workspace
```

Tests never call real providers: end-to-end tests in `tests/` start the real
binary against `wiremock` upstreams using fixtures in `tests/fixtures/`.

Workspace layout: `gateway-core` (types, traits, pipeline; no I/O),
`gateway-providers` (upstream adapters), `gateway-policies` (auth, routing),
`gateway-server` (axum app and composition root in `main.rs`).
