# LLM Gateway

A small, self-hosted, OpenAI-compatible proxy for LLM providers. Point an
OpenAI SDK's `base_url` at the gateway and keep your code unchanged. See
[`docs/SPEC.md`](docs/SPEC.md) for the design and the phased build plan.

**Status: Phase 2 (usage meter).** OpenAI upstream only; streaming and
non-streaming; gateway API-key auth; per-request token and cost metering in
SQLite with a usage report. Rate limiting, caching, PII redaction and other
providers arrive in later phases.

## Quick start

```bash
cp config.example.toml config.toml        # edit clients/providers as needed

# Keys live in environment variables named by `api_key_env` in the config.
export GW_KEY_RESUME_TAILOR="choose-a-long-random-key"   # what clients present
export OPENAI_API_KEY="sk-..."                            # what the gateway presents upstream
export GW_ADMIN_KEY="another-long-random-key"             # for /admin/usage (separate from client keys)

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

## Usage metering

With a `[usage]` section, every successful request is recorded (client,
provider, model, prompt/completion tokens, cost, latency) in SQLite. Prices
come from `[pricing]` (USD per 1M tokens). For streaming requests the gateway
asks the upstream for `stream_options.include_usage` and reads the final
chunk; if your client did not ask for usage, that chunk is not forwarded to
it. A failure to record usage is logged at `warn` and never fails the request.

```bash
curl -H "Authorization: Bearer $GW_ADMIN_KEY" \
  "localhost:8080/admin/usage?client=resume-tailor&from=2026-01-01&to=2026-02-01"
```

`client`, `from` (inclusive) and `to` (exclusive) are optional; times are
RFC 3339 or `YYYY-MM-DD` (UTC). The response lists totals per
client/provider/model.

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness probe, no auth. |
| `POST /v1/chat/completions` | OpenAI chat completions. Needs `Authorization: Bearer <gateway key>`. |
| `GET /admin/usage` | Usage totals. Needs the admin key; only exists when `[usage]` and `[admin]` are configured. |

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
`gateway-providers` (upstream adapters), `gateway-policies` (auth, routing, pricing, SQLite usage store),
`gateway-server` (axum app and composition root in `main.rs`).
