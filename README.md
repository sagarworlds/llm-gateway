# LLM Gateway

A small, self-hosted, OpenAI-compatible proxy for LLM providers. Point an
OpenAI SDK's `base_url` at the gateway and keep your code unchanged. See
[`docs/SPEC.md`](docs/SPEC.md) for the full design.

## Implemented

- OpenAI-compatible `POST /v1/chat/completions`, streaming (SSE) and
  non-streaming, served by OpenAI, Anthropic or Ollama upstreams (requests and
  responses are translated; clients always see the OpenAI format).
- Glob routing rules with ordered fallback: when a provider fails with a
  retryable error the next one is tried, and `X-Gateway-Provider` says who
  answered.
- Per-client gateway API keys; upstream keys stay on the server.
- OpenAI-shaped error responses.
- `GET /health`.
- Operations: JSON logs with a request id on every line, `X-Request-Id`
  header, graceful shutdown, request/stream timeouts, request body size limit
  and a multi-stage distroless Docker image.
- Usage metering: tokens, cost and latency per request in SQLite, priced from
  config, with a `GET /admin/usage` report.
- Response cache for non-streaming requests (in-process, TTL-bounded), with
  per-request opt-in/opt-out and an `X-Gateway-Cache: hit|miss` header.
- Per-client rate limiting (token bucket; `429` with `Retry-After`).
- PII redaction: emails, phone numbers, card numbers, PANs and custom
  patterns are masked before the upstream call and restored in the response,
  streamed or not.

## Proposed

- Later ideas: caching streamed responses, translating tool calls between
  providers, Redis-backed cache and rate limiter, per-client budgets.

## Quick start

```bash
cp config.example.toml config.toml        # edit clients/providers as needed

# Keys live in environment variables named by `api_key_env` in the config.
export GW_KEY_RESUME_TAILOR="choose-a-long-random-key"   # what clients present
export OPENAI_API_KEY="sk-..."                            # what the gateway presents upstream
export ANTHROPIC_API_KEY="sk-ant-..."                      # or delete the anthropic provider from the config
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

## Running in production

### Logs

Logs are JSON, one object per line on stdout (`log_format = "text"` gives
readable lines for development; `RUST_LOG` sets the level, default `info`).
Every request gets an id, taken from a short, safe `X-Request-Id` request
header or generated, and returned in the `X-Request-Id` response header. Every
log line written while handling the request carries it, with the caller's
client id once known, in the `span` object:

```json
{"timestamp":"2026-12-02T10:00:00Z","level":"INFO","message":"request completed","method":"POST","path":"/v1/chat/completions","status":200,"latency_ms":412,"target":"gateway_server::middleware","span":{"request_id":"7b0c...","client":"resume-tailor","name":"request"}}
```

`latency_ms` is the time until the response *starts*; a stream keeps flowing
after that. `/health` is only logged at `debug` so probes do not fill the log.
Message text and original (redacted) values are never logged.

### Limits and timeouts

All in `[server]`, all optional:

| Setting | Default | Meaning |
|---|---|---|
| `max_body_bytes` | 4 MiB | Larger request bodies get `413`. Checked after authentication, so unauthenticated callers get `401` and are never read. |
| `request_timeout_secs` | 120 | Whole-request limit up to the first response byte (body read, cache, every provider attempt including fallbacks, wait for the first stream chunk). Over it: `504` with `timeout_error`. Keep it above the sum of the `timeout_secs` of the providers in your longest fallback chain. |
| `stream_idle_timeout_secs` | 60 | A stream that sends nothing for this long is cut off with an error event (and the upstream request is dropped). A healthy stream may run as long as it likes. |
| `shutdown_timeout_secs` | 30 | See below. |

### Graceful shutdown

On `SIGTERM` or Ctrl-C the gateway stops accepting connections and lets
in-flight requests, streams included, finish. After `shutdown_timeout_secs`
whatever is still running is dropped and the process exits, so a stuck request
cannot block a deploy. Set your orchestrator's termination grace period a bit
above that value.

### Docker

```bash
docker build -t llm-gateway .

docker run --rm -p 8080:8080 \
  -v "$PWD/config.toml:/etc/gateway/config.toml:ro" \
  -v gateway-data:/data \
  -e GW_KEY_RESUME_TAILOR -e OPENAI_API_KEY -e GW_ADMIN_KEY \
  llm-gateway
```

The image is built in two stages and runs the binary on
`gcr.io/distroless/cc-debian12:nonroot` (no shell, non-root user). In your
config, listen on `0.0.0.0:8080` and set `sqlite_path = "/data/gateway.db"` so
the usage database lands on the volume. Distroless has no shell or `curl`, so
use your orchestrator's HTTP probe on `GET /health` rather than a Docker
`HEALTHCHECK`. `config.example.toml` is included at
`/etc/gateway/config.example.toml` for reference.

## Providers, routing and fallback

Three provider kinds are supported, each translated to and from the OpenAI
format so clients never change:

| `kind` | Upstream API | `api_key_env` |
|---|---|---|
| `openai` | chat completions (also OpenAI-compatible servers) | required |
| `anthropic` | Messages API (`/v1/messages`) | required |
| `ollama` | `/api/chat` | optional (only behind an authenticating proxy) |

```toml
[[providers]]
name = "anthropic"
kind = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "ANTHROPIC_API_KEY"
models = ["claude-*"]

[routing]
rules = [
  { model = "claude-*", providers = ["anthropic"] },
  { model = "gpt-*",    providers = ["openai", "backup-openai"] },   # first = primary
]
```

**Routing.** The first rule whose `model` glob matches picks the providers, in
order. A provider named in a rule is used even if its own `models` list does
not match, and the model name is sent to it as written, so the provider must
know that name. Models no rule matches go to every provider whose `models`
list matches, in config order. With no `[routing]` section, that is all
routing there is.

**Fallback.** Only *retryable* failures move on to the next provider:
timeouts, connection errors, `429` and `5xx`.

- If the first provider rejects the request itself (`400`, `404`, `422`), no
  other provider is tried and its message is passed through: `400`/`422` as
  `400 invalid_request_error`, `404` as `404 model_not_found`. A provider
  answering `401`/`403` means the *gateway's* key was refused, so the client
  gets a `502`, not a message about its own key.
- If every provider fails, the client gets `502 upstream_error` listing each
  attempt. A rejection that follows an earlier outage is reported this way too,
  because a fallback may reject a model name the primary would have accepted.
- Streams can fall back only until the first chunk has been sent; a failure
  after that arrives as an error event and the stream ends.
- Usage is recorded under the provider that actually answered.

**Translation notes.**

- Anthropic: system messages become the top-level `system` field;
  `max_tokens` is mandatory there, so requests without it get 4096;
  `stop` becomes `stop_sequences`. OpenAI-only options with no equivalent
  (`stream_options`, `user`, `n`, ...) are not forwarded, and values outside
  Anthropic's ranges (such as `temperature` above 1) are rejected by Anthropic
  and passed through as a `400`.
- Ollama: `max_tokens` becomes `options.num_predict`; `temperature`, `top_p`,
  `seed` and `stop` move under `options`; token counts come from
  `prompt_eval_count` and `eval_count` (when Ollama omits them, no usage is
  recorded).
- Only plain text messages are translated: tool calls, images and other
  content types are not.

## PII redaction

With a `[redaction]` section, sensitive values in message contents are
replaced by placeholders before the request reaches the cache or any
provider, and put back in the response:

```text
client sends   Mail alice@example.com or call +91 98765 43210
provider sees  Mail <EMAIL_1> or call <PHONE_1>
client gets    (the provider's reply, with <EMAIL_1> / <PHONE_1> restored)
```

Placeholders are numbered per request and the same value always gets the same
placeholder within a request, so the model can still refer to "<EMAIL_1>"
consistently. Restoration also works on streamed responses, even when a
placeholder is split across chunks.

Built-in patterns (`patterns`, all enabled when omitted): `email`,
`phone_in` (Indian mobile numbers), `phone_intl` (`+` country-code numbers),
`credit_card` (13-19 digits that pass the Luhn checksum) and `pan_in` (Indian
PAN). Add your own with `custom = [{ name = "EMPLOYEE_ID", regex = "EMP-\\d{6}" }]`;
`name` (upper-case letters, digits, `_`) becomes the placeholder label. An
unknown pattern name or an invalid regex stops startup with a clear message.

Things to know:

- This is pattern matching, not a guarantee: names, addresses and anything
  that does not match a pattern are sent as written.
- Only message `content` is redacted, not other request fields.
- The cache stores *masked* responses and restores each request's own values,
  so it holds no PII at rest; two requests that differ only in a masked value
  can share a cache entry.
- Original values are never logged (debug logs record only how many values
  were masked).
- A model may rewrite or drop a placeholder in its reply; a rewritten one is
  returned as the model wrote it.

## Rate limiting

Give a client a `rate_limit` in its `[[clients]]` entry to throttle it:

```toml
[[clients]]
id = "resume-tailor"
api_key_env = "GW_KEY_RESUME_TAILOR"
rate_limit = { requests_per_minute = 60, burst = 10 }
```

Each client has its own token bucket of `burst` requests that refills at
`requests_per_minute`. A request over the limit gets `429` with an OpenAI-style
`rate_limit_error` body and a `Retry-After` header (whole seconds). Streaming
and cached requests count too, and the check runs right after authentication,
so rejected requests never reach the cache or a provider. Requests that fail
authentication use up nobody's allowance. Clients without `rate_limit` are
not throttled; limits are per process and reset on restart.

## Response cache

With a `[cache]` section, identical non-streaming requests are answered from
memory instead of calling the provider. The key is a SHA-256 over the client,
model, messages (whitespace and line endings normalized) and all parameters,
so clients never see each other's cached answers.

By default (`only_deterministic = true`) only requests with
`"temperature": 0` are cached. Per request, send `X-Gateway-Cache: on` to
cache anyway, or `X-Gateway-Cache: off` to bypass the cache. Every response
carries `X-Gateway-Cache: hit` or `miss` when the cache is enabled; streamed
and non-cacheable requests are reported as `miss`. Failed upstream calls are
never cached. Cache hits are recorded in usage with `cache_hit = true` and
cost 0 (token counts are those of the cached response).

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness probe, no auth. |
| `POST /v1/chat/completions` | OpenAI chat completions. Needs `Authorization: Bearer <gateway key>`. May return `429` (rate limited). The response header `X-Gateway-Provider` names the provider that answered. |
| `GET /admin/usage` | Usage totals. Needs the admin key; only exists when `[usage]` and `[admin]` are configured. |

Errors use the OpenAI JSON shape (`{"error": {"message", "type", ...}}`):
401 `authentication_error`, 429 `rate_limit_error`, 400 `invalid_request_error`,
413 `invalid_request_error` (body too large), 404 `model_not_found` (also when a
provider rejects the model), 504 `timeout_error`,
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
