# LLM Gateway

A small, self-hosted, OpenAI-compatible proxy that sits between your
applications and LLM providers. Point an OpenAI SDK's `base_url` at the
gateway and get provider routing and fallback, rate limiting, PII redaction,
response caching and cost tracking, without changing application code.

Written in Rust. One static binary, one TOML config file, three providers
(OpenAI, Anthropic, Ollama).

## Contents

- [How it works](#how-it-works)
- [Implemented](#implemented)
- [Proposed](#proposed)
- [Quick start](#quick-start)
- [Using the gateway](#using-the-gateway)
- [Configuration](#configuration)
- [Features](#features)
  - [Providers, routing and fallback](#providers-routing-and-fallback)
  - [Reliability](#reliability)
  - [Model aliases and access](#model-aliases-and-access)
  - [PII redaction](#pii-redaction)
  - [Response cache](#response-cache)
  - [Rate limiting](#rate-limiting)
  - [Usage metering](#usage-metering)
  - [Observability](#observability)
- [API reference](#api-reference)
- [Operations](#operations)
- [Security notes](#security-notes)
- [Architecture](#architecture)
- [Development](#development)

## How it works

Every request to `POST /v1/chat/completions` passes through the same
pipeline. Each stage is optional and switched on by its config section.

```text
Client (OpenAI SDK)
   │  POST /v1/chat/completions   Authorization: Bearer <gateway key>
   ▼
 1. Authenticate       gateway key -> client
 2. Rate limit         token bucket per client                 -> 429 when over
 3. Redact PII         mask values, keep a per-request restore map
 4. Cache lookup       hit -> jump to step 8
 5. Route              ordered candidate providers for the model
 6. Provider adapter   OpenAI | Anthropic | Ollama; next candidate on a retryable error
 7. Cache store        cacheable requests only (masked response)
 8. Restore PII        placeholders -> original values
 9. Meter usage        tokens x prices -> SQLite
   ▼
Client
```

Clients always speak the OpenAI chat-completions format; the gateway
translates to and from each provider's native API, streaming included.

## Implemented

- OpenAI-compatible `POST /v1/chat/completions`, streaming (SSE) and
  non-streaming, served by OpenAI, Anthropic or Ollama upstreams.
- Glob routing rules with ordered fallback on retryable errors; the
  `X-Gateway-Provider` response header names the provider that answered.
- Model aliases and per-provider model names: a rule can map `fast` to a
  different real model for each provider, including a cheaper model on the
  same provider as a fallback.
- `GET /v1/models`, filtered to what the calling client may use.
- Per-client model allowlists (`allowed_models`).
- Reliability: retry with backoff (honouring `Retry-After`) and a per-provider
  circuit breaker (opt in with `[resilience]`), cache single-flight so a burst
  of identical requests costs one provider call, an optional memory-bounded
  cache, and usage written in the background with optional retention.
- Per-client gateway API keys; upstream keys never leave the server.
- Per-client rate limiting (token bucket; `429` with `Retry-After`).
- PII redaction before the upstream call and restoration in the response,
  streamed or not (emails, phone numbers, card numbers, PANs, custom patterns).
- Response cache for non-streaming requests, with per-request opt-in/opt-out
  and an `X-Gateway-Cache: hit|miss` header.
- Usage metering (tokens, cost, latency) in SQLite, priced from config, with a
  `GET /admin/usage` report.
- Observability: a Prometheus `GET /metrics` endpoint (requests, latency,
  cache outcomes, provider calls, circuit state, tokens and cost) and a
  `GET /ready` readiness probe that also turns unready as shutdown begins, and
  OpenTelemetry traces over OTLP/HTTP (`[tracing]`): one trace per request with
  a span for the cache lookup and for every provider attempt, continuing the
  caller's W3C `traceparent`.
- OpenAI-shaped error responses.
- One choice per request: `n` other than `1` is rejected with
  `400 invalid_request_error` for every provider, streamed or not.
- Operations: JSON logs with a request id on every line, `X-Request-Id`
  header, graceful shutdown, request and stream timeouts, request body size
  limit, `GET /health` and `GET /ready`, and a multi-stage distroless Docker image.

## Proposed

- Caching of streamed responses.
- Tool calling (today requests that use it are refused with a clear `400`;
  only plain text messages are translated).
- Redis-backed cache and rate limiter for multi-instance deployments.
- Per-client budgets with a hard cut-off.
- Forwarding `traceparent` to providers, and exporting metrics or logs over
  OpenTelemetry (traces are exported today; metrics are served to Prometheus).

## Quick start

Prerequisites: a recent stable Rust toolchain, or Docker.

```bash
cp config.example.toml config.toml        # edit clients and providers as needed

# Keys are read from the environment variables named by `api_key_env`. Leading and trailing whitespace (such as a trailing newline) is ignored.
export GW_KEY_RESUME_TAILOR="choose-a-long-random-key"   # what your client presents
export OPENAI_API_KEY="sk-..."                            # what the gateway presents upstream
export ANTHROPIC_API_KEY="sk-ant-..."                     # or delete the anthropic provider
export GW_ADMIN_KEY="another-long-random-key"             # for /admin/usage

cargo run --release -p gateway-server -- config.toml
```

The config path is the first argument, else `$GATEWAY_CONFIG`, else
`./config.toml`. An invalid config prints a clear error and exits non-zero.

Check that it is up and send a request:

```bash
curl localhost:8080/health

curl localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $GW_KEY_RESUME_TAILOR" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
```

To run in Docker instead, see [Docker](#docker).

## Using the gateway

Use any OpenAI-compatible client and change only the base URL and key.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="<gateway key>")

response = client.chat.completions.create(
    model="claude-3-5-haiku-latest",   # routed to Anthropic by your config
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)

for chunk in client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

With `curl`, add `"stream": true` to the body and `-N` to the command to
receive server-sent events.

## Configuration

The gateway is configured by one TOML file. Unknown keys and sections are
rejected at startup, so typos fail loudly. Secrets never appear in the file:
each entry names the environment variable that holds its key. A fully
commented starting point is in [`config.example.toml`](config.example.toml).

| Section | Purpose | Required |
|---|---|---|
| `[server]` | Listen address, limits, timeouts, log format | yes (`listen`) |
| `[[clients]]` | Applications allowed to call the gateway, with optional rate limit | yes, at least one |
| `[[providers]]` | Upstream providers and the models they serve | yes, at least one |
| `[routing]` | Model-to-provider rules with fallback order | no |
| `[resilience]` | Retries and the provider circuit breaker | no (off when absent) |
| `[cache]` | Response cache | no (off when absent) |
| `[redaction]` | PII redaction | no (off when absent) |
| `[metrics]` | Prometheus `/metrics` endpoint | no (off when absent) |
| `[tracing]` | OpenTelemetry trace export (OTLP/HTTP) | no (off when absent) |
| `[usage]` | SQLite usage metering | no (off when absent) |
| `[admin]` | Key for `GET /admin/usage`; needs `[usage]` | no |
| `[pricing]` | USD per 1M tokens, by `provider/model` glob | no |

`[server]`

| Key | Default | Description |
|---|---|---|
| `listen` | required | Address to bind, e.g. `0.0.0.0:8080`. |
| `max_body_bytes` | `4194304` | Largest accepted request body. |
| `request_timeout_secs` | `120` | Whole-request limit up to the first response byte. |
| `stream_idle_timeout_secs` | `60` | Longest silence tolerated inside a stream. |
| `shutdown_timeout_secs` | `30` | How long shutdown waits for in-flight requests. |
| `log_format` | `"json"` | `"json"` or `"text"`. |

`[[clients]]`

| Key | Default | Description |
|---|---|---|
| `id` | required | Client name, used in usage records and logs. |
| `api_key_env` | required | Environment variable holding the client's key. |
| `rate_limit` | none | `{ requests_per_minute, burst }`; see [Rate limiting](#rate-limiting). |
| `allowed_models` | any model | Globs of model names this client may request; see [Model aliases and access](#model-aliases-and-access). |

`[[providers]]`

| Key | Default | Description |
|---|---|---|
| `name` | required | Unique provider name, used by `[routing]`. |
| `kind` | required | `"openai"`, `"anthropic"` or `"ollama"`. |
| `base_url` | required | Provider endpoint, e.g. `https://api.openai.com/v1`. |
| `api_key_env` | required except for `ollama` | Environment variable holding the upstream key. |
| `models` | required | Globs of model names this provider serves, e.g. `["gpt-*"]`. |
| `timeout_secs` | `60` | Bounds one provider call (and the wait for stream headers). |

`[cache]`: `enabled` (`true`), `max_entries` (`10000`) or `max_bytes` (not
both), `ttl_secs` (`3600`, at most 10 years = `315360000`), `only_deterministic`
(`true`). `[redaction]`: `enabled` (`true`), `patterns` (all built-ins),
`custom`. `[usage]`: `sqlite_path`, `write_buffer` (`10000`), `retention_days`.
`[admin]`: `api_key_env`. `[metrics]`: `enabled` (`true`), `api_key_env`.
`[tracing]`: `enabled` (`true`), `otlp_endpoint` (required), `service_name`
(`"llm-gateway"`), `sample_ratio` (`1.0`), `headers_env`.
`[resilience]`: `retries` (`1`), `retry_backoff_ms`
(`200`), `max_retry_wait_secs` (`5`), `breaker_failure_threshold` (`5`),
`breaker_cooldown_secs` (`30`). Details are in the feature sections below.

## Features

### Providers, routing and fallback

| `kind` | Upstream API | `api_key_env` |
|---|---|---|
| `openai` | Chat completions (also OpenAI-compatible servers) | required |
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

**Routing.** The first rule whose `model` glob matches selects the providers,
in order. A provider named in a rule is used even if its own `models` list
does not match. By default the model name is sent to it unchanged, so that
provider must know the name; a target written as
`{ provider = "...", model = "..." }` sends that name instead (see
[Model aliases and access](#model-aliases-and-access)). Models that match no rule go to every provider whose
`models` list matches, in config order. Without a `[routing]` section that is
all the routing there is.

**Fallback.** Only retryable failures move on to the next provider: timeouts,
connection errors, `429` and `5xx`.

- If the first provider rejects the request itself (`400`, `404`, `422`), no
  other provider is tried and its message is passed through: `400`/`422` as
  `400 invalid_request_error`, `404` as `404 model_not_found`. A provider
  answering `401`/`403` means the gateway's own key was refused, so the client
  gets a `502` rather than a message about its own key.
- If every provider fails, the client gets `502 upstream_error` listing each
  attempt. A rejection that follows an earlier outage is reported this way
  too, because a fallback may reject a model name the primary would accept.
  Connection and timeout failures are described by kind (for example `could
  not connect to upstream`); the upstream URL and the underlying error appear
  only in the server log.
- A stream can fall back only until its first chunk has been sent; a failure
  after that arrives as an error event and the stream ends.
- Usage is recorded under the provider that actually answered.

Connections to HTTPS providers use HTTP/2 when the provider supports it, so
many concurrent requests can share one connection.

**Translation notes.**

- Anthropic: system messages become the top-level `system` field. `max_tokens`
  is mandatory there, so requests without it get 4096. `stop` becomes
  `stop_sequences`. OpenAI-only options with no equivalent (`stream_options`,
  `user`, and similar) are not forwarded. Values outside Anthropic's
  ranges (for example `temperature` above 1) are rejected by Anthropic and
  passed through as a `400`.
- Ollama: `max_tokens` becomes `options.num_predict`; `temperature`, `top_p`,
  `seed` and `stop` move under `options`. Token counts come from
  `prompt_eval_count` and `eval_count`; when Ollama omits them, no usage is
  recorded.
- Only plain text is translated. `content` may be a string or an array of
  `text` parts (joined with newlines), and the `developer` role is treated as
  `system`. Images and other part types get a `400`, and so does any request
  that uses tool calling (`tools`, `functions`, `tool_choice`,
  `function_call`; `tool_choice: "none"` and empty `tools` are fine), because
  tool calls in a reply cannot be represented and would otherwise be lost.
- `response_format` is passed to OpenAI-kind providers only; Anthropic and
  Ollama do not receive it.

### Reliability

Add a `[resilience]` section to turn on retries and the circuit breaker. Without
it, providers are simply tried in order, as before.

```toml
[resilience]
retries = 1                      # extra attempts on the last-resort provider (0 = none)
retry_backoff_ms = 200           # first pause; later pauses double, with jitter
max_retry_wait_secs = 5          # longest pause, and longest Retry-After obeyed
breaker_failure_threshold = 5    # consecutive failures that open a circuit (0 = no breaker)
breaker_cooldown_secs = 30       # how long an open circuit refuses calls
```

**Retries.** After a transient failure (timeout, connection error, `429`,
`5xx`) the *last* provider in the chain is retried, pausing `retry_backoff_ms`,
then twice that, and so on. If the provider sent a `Retry-After` header (whole
seconds) it is obeyed instead, unless it asks for more than
`max_retry_wait_secs`, in which case the request gives up at once rather than
stall. Earlier providers are not retried: with a fallback available, moving on
beats hammering a failing provider. Rejections (`4xx`) are never retried. For
streams, retries happen only while the stream cannot start. Retries count
against `request_timeout_secs`.

**Circuit breaker.** After `breaker_failure_threshold` consecutive transient
failures a provider's circuit opens and it is skipped for
`breaker_cooldown_secs` **while another provider is available**, so a dead
primary no longer costs every request its full timeout. After the cooldown one
trial request is sent; success closes the circuit, failure reopens it. The last
provider in the chain is always tried even if its circuit is open, so the
breaker can never turn into a total outage. A client error (`4xx`) shows the
provider is answering and does not count as a failure. Breaker state lives in
memory, per process.

**Cache single-flight.** When the cache is enabled, identical cacheable requests
that arrive while one is already being fetched wait for that fetch instead of
each calling the provider, so a burst of N identical requests costs one provider
call. The waiters are served like cache hits (and reported as `hit`). If the
fetch fails or its request is cancelled, the waiters fetch for themselves.

**Usage writes.** Usage records are queued and written to SQLite in batches by a
background task, so requests no longer wait for the database. Reports
(`/admin/usage`) wait for the queue first, so they always include every request
accepted before the report was asked for, and graceful shutdown writes out what
is queued. The queue holds `write_buffer` records (default 10000); if it ever
fills, further records are dropped with a warning rather than slowing requests.
Set `write_buffer = 0` to write each record before responding. `retention_days`
deletes older usage once at startup and then hourly.

### Model aliases and access

**Aliases and per-provider names.** A routing target can name the model to ask
that provider for. A rule whose `model` has no wildcard is an alias:

```toml
[routing]
rules = [
  # "fast" is the name clients use; each provider is asked for a model it serves.
  { model = "fast", providers = [
      { provider = "openai", model = "gpt-4o-mini" },
      { provider = "ollama", model = "llama3.1" },       # fallback, different name
  ]},
  # The same provider twice: fall back to a cheaper model.
  { model = "smart", providers = [
      { provider = "openai", model = "gpt-4o" },
      { provider = "openai", model = "gpt-4o-mini" },
  ]},
]
```

Plain names (`providers = ["openai", "ollama"]`) keep working. Listing the
same provider twice is allowed only with different models. Usage, prices and
the cache work with the model actually sent upstream: price an alias by the real
model (`"openai/gpt-4o-mini"`), and cache hits count under the same name as the
original call. The response's `model` field is whatever the provider reports.

**Per-client access.** Give a client `allowed_models` (globs, matched against
the model name as the client requests it) to restrict it:

```toml
[[clients]]
id = "intern-bot"
api_key_env = "GW_KEY_INTERN"
allowed_models = ["fast", "gpt-4o-mini"]   # the alias, and one concrete model
```

Any other model gets `403` with `permission_error`. The check runs before
redaction, the cache and routing, so nothing can get around it. Because it
matches the requested name, allowing `fast` does not allow the model behind it.
A client without `allowed_models` can use any model, and an empty list is a
startup error (it would lock the client out of everything).

**Model list.** `GET /v1/models` returns an OpenAI-style list of the models the
calling client may use. It lists exact names from your config: aliases (rule
`model` values without a wildcard) and provider `models` entries without a
wildcard. Wildcard entries such as `gpt-*` cannot be enumerated, so they are
not listed, although requests for matching names still work. To make a model
discoverable, name it exactly, e.g. `models = ["gpt-4o-mini", "gpt-*"]`.
Aliases show `owned_by: "gateway"`. The endpoint needs a gateway key and counts
toward the client's rate limit.

### PII redaction

With a `[redaction]` section, sensitive values in message contents are
replaced by placeholders before the request reaches the cache or any
provider, and restored in the response:

```text
client sends   Mail alice@example.com or call +91 98765 43210
provider sees  Mail <EMAIL_1> or call <PHONE_1>
client gets    the provider's reply, with <EMAIL_1> and <PHONE_1> restored
```

Placeholders are numbered per request, and the same value always receives the
same placeholder within a request, so the model can refer to it consistently.
Restoration also works on streamed responses, including when a placeholder is
split across chunks.

Built-in patterns (`patterns`; all are enabled when omitted):

| Pattern | Matches |
|---|---|
| `email` | Email addresses |
| `phone_in` | Indian mobile numbers |
| `phone_intl` | Numbers with a `+` country code |
| `credit_card` | 13-19 digit numbers that pass the Luhn checksum |
| `pan_in` | Indian PAN |

Add your own with
`custom = [{ name = "EMPLOYEE_ID", regex = "EMP-\\d{6}" }]`. The `name`
(upper-case letters, digits and `_`) becomes the placeholder label. An unknown
pattern name or an invalid regex stops startup with a clear message.

Things to know:

- This is pattern matching, not a guarantee: names, addresses and anything
  that matches no pattern are sent as written.
- Only message `content` is redacted, not other request fields.
- The cache stores masked responses and restores each request's own values,
  so it holds no PII at rest. Two requests that differ only in a masked value
  can share a cache entry.
- A model may rewrite or drop a placeholder in its reply; a rewritten one is
  returned as the model wrote it.

### Response cache

With a `[cache]` section, identical non-streaming requests are answered from
memory instead of calling a provider. The key is a SHA-256 over the client,
model, messages (whitespace and line endings normalized) and all parameters,
so clients never see each other's cached answers.

By default (`only_deterministic = true`) only requests with
`"temperature": 0` are cached. Per request, send `X-Gateway-Cache: on` to
cache anyway, or `X-Gateway-Cache: off` to bypass the cache. When the cache is
enabled every response carries `X-Gateway-Cache: hit` or `miss`; streamed and
non-cacheable requests are reported as `miss`. Failed upstream calls are never
cached. Cache hits are recorded in usage with `cache_hit = true` and cost 0
(token counts are those of the cached response).

The cache is bounded by `max_entries` (the default, 10000 responses) or, to keep
memory predictable whatever the answers' size, by `max_bytes` (approximate
size: response text plus a fixed allowance per entry). Set one, not both. A
response bigger than the whole `max_bytes` budget is simply not kept.
Identical requests arriving together share one provider call; see
[Reliability](#reliability).

### Rate limiting

Give a client a `rate_limit` to throttle it:

```toml
[[clients]]
id = "resume-tailor"
api_key_env = "GW_KEY_RESUME_TAILOR"
rate_limit = { requests_per_minute = 60, burst = 10 }
```

Each client has its own token bucket of `burst` requests that refills at
`requests_per_minute`. A request over the limit gets `429` with an
OpenAI-style `rate_limit_error` body and a `Retry-After` header in whole
seconds. Streaming and cached requests count too. The check runs right after
authentication, so rejected requests never reach the cache or a provider, and
requests that fail authentication use up nobody's allowance. Clients without
`rate_limit` are not throttled. Limits are per process and reset on restart.

### Usage metering

With a `[usage]` section, every successful request is recorded in SQLite:
client, provider, model, prompt and completion tokens, cost and latency. Prices
come from `[pricing]` in USD per 1M tokens, keyed by `provider/model` globs
(the most specific match wins; a model with no entry is recorded at cost 0 and
a warning is logged). For streaming requests the gateway asks the upstream for
usage and reads it from the final chunk; if your client did not ask for usage,
that chunk is not forwarded to it. A failure to record usage is logged at
`warn` and never fails the request. Records are written in the background; see
[Reliability](#reliability) for the queue, retention and what a clean shutdown
guarantees.

```toml
[usage]
sqlite_path = "gateway.db"

[admin]
api_key_env = "GW_ADMIN_KEY"     # must differ from every client key

[pricing]
"openai/gpt-4o-mini" = { input = 0.15, output = 0.60 }
"ollama/*"           = { input = 0.0,  output = 0.0 }
```

```bash
curl -H "Authorization: Bearer $GW_ADMIN_KEY" \
  "localhost:8080/admin/usage?client=resume-tailor&from=2026-01-01&to=2026-02-01"
```

```json
{"totals":[{"client":"resume-tailor","provider":"openai","model":"gpt-4o-mini",
  "requests":42,"prompt_tokens":5120,"completion_tokens":3310,"total_tokens":8430,
  "cost_usd":0.002754,"cache_hits":6}]}
```

`client`, `from` (inclusive) and `to` (exclusive) are optional. Times are
RFC 3339 or `YYYY-MM-DD` (UTC). The response lists totals per
client, provider and model.

### Observability

Readiness, metrics and traces for the systems that run the gateway. None of
them exposes prompts or responses.

**Readiness: `GET /ready`.** `/health` only says the process is alive.
`/ready` says it can take traffic: it answers `200` with
`{"status":"ready","checks":{"usage_database":"ok"}}` and `503` when a check
fails or shutdown has begun (`"status":"not_ready"` or `"shutting_down"`, with
the reason beside the failing check). It needs no key. Today the only check is
the usage database (only when `[usage]` is set): the gateway runs a write that
changes nothing, which fails when the database is read-only or its write lock
is held elsewhere (a full disk is not detected); a check that takes longer than
2 seconds counts as failed. Point your load
balancer or Kubernetes `readinessProbe` here and `livenessProbe` at `/health`.
Readiness turns to `shutting_down` the moment the shutdown signal arrives, so
probes on kept-alive connections steer traffic away while in-flight requests
finish.

**Metrics: `GET /metrics`.** Enable it with a `[metrics]` section:

```toml
[metrics]
api_key_env = "GW_METRICS_KEY"   # Prometheus must send this as a bearer token
```

Without `api_key_env` the endpoint is open (and the gateway warns at startup),
because it shows every client's traffic and spend: protect it by network
instead. A client's own gateway key is not accepted. `enabled = false` turns
the section off without removing it.

```yaml
# prometheus.yml
scrape_configs:
  - job_name: llm-gateway
    authorization: { credentials_file: /etc/prometheus/gateway-metrics-key }
    static_configs: [{ targets: ["gateway:8080"] }]
```

| Metric | Labels | Meaning |
|---|---|---|
| `gateway_http_requests_total` | `route`, `method`, `status` | Requests by route template and status code. |
| `gateway_http_request_duration_seconds` | `route` | Time until the response starts (for a stream, the first byte). |
| `gateway_http_requests_in_flight` | | Requests being handled, until their response starts. |
| `gateway_auth_failures_total` | | Requests with a missing or unknown key. |
| `gateway_rate_limited_total` | `client` | Requests refused by the rate limiter. |
| `gateway_cache_requests_total` | `client`, `result` | `hit`, `coalesced` (shared an identical in-flight fetch), `miss`, or `bypass` (streaming, opted out or not cacheable). Absent when the cache is off. |
| `gateway_provider_attempts_total` | `provider`, `outcome` | Provider calls: `success`, `transient` (timeout, connection error, `429`, `5xx`) or `rejected` (other `4xx`). A retry is another attempt. |
| `gateway_provider_attempt_duration_seconds` | `provider` | Duration of provider calls (for a stream, until the first chunk). |
| `gateway_provider_retries_total` | `provider` | Calls repeated after a transient failure. |
| `gateway_provider_skipped_total` | `provider` | Times a provider was passed over because its circuit was open. |
| `gateway_provider_circuit_open` | `provider` | `1` while the circuit is open or on trial. Only with the breaker enabled. |
| `gateway_tokens_total` | `client`, `provider`, `direction` | Tokens used (`prompt` or `completion`); cache hits count the tokens they served. Needs `[usage]`. |
| `gateway_cost_usd_total` | `client`, `provider` | Cost as priced by `[pricing]`; cache hits cost `0`. Needs `[usage]`. |
| `gateway_usage_records_dropped_total` | | Usage records lost because the write queue was full. Needs `[usage]`. |
| `gateway_uptime_seconds`, `gateway_build_info` | `version` | Uptime and the running version. |

Useful queries:

```promql
# Error ratio of chat requests (5xx)
sum(rate(gateway_http_requests_total{route="/v1/chat/completions",status=~"5.."}[5m]))
  / sum(rate(gateway_http_requests_total{route="/v1/chat/completions"}[5m]))

# p95 time to first byte
histogram_quantile(0.95, sum by (le) (rate(gateway_http_request_duration_seconds_bucket{route="/v1/chat/completions"}[5m])))

# Cache hit ratio (coalesced requests count as hits)
sum(rate(gateway_cache_requests_total{result=~"hit|coalesced"}[1h]))
  / sum(rate(gateway_cache_requests_total{result!="bypass"}[1h]))

# Spend per client over a day
sum by (client) (increase(gateway_cost_usd_total[1d]))

# A provider whose circuit is open
gateway_provider_circuit_open == 1
```

Labels use only values you configure (client ids, provider names), route
templates and status codes. The model a client asks for is deliberately not a
label, and unknown URLs share one `unmatched` route, so callers cannot grow the
number of series. Counters reset when the process restarts, as Prometheus
expects. The numbers come from the live process, so unlike the SQLite usage
report they are not affected by retention and cover only the time since start.

**Tracing: `[tracing]`.** With a collector or a hosted backend that accepts
OTLP over HTTP, the gateway exports one trace per request:

```toml
[tracing]
otlp_endpoint = "http://otel-collector:4318"   # `/v1/traces` is added for you
service_name = "llm-gateway"                    # default
sample_ratio = 1.0                              # share of new traces to record
# headers_env = "GW_OTLP_HEADERS"               # "name=value,name2=value2", e.g. an API key
```

Only OTLP over HTTP with protobuf is supported (the usual port is `4318`, not
the gRPC `4317`). Each trace has these spans:

| Span | Kind | Attributes |
|---|---|---|
| `POST /v1/chat/completions` | server | `request_id`, `client`, `http.route`, `http.request.method`, `http.response.status_code`; marked as an error for `5xx` |
| `cache.lookup` | internal | `result`: `hit`, `coalesced`, `miss` or `bypass`. Only when the cache is on; a coalesced request's span lasts as long as it waited for the leader. |
| `provider.call` | client | `provider`, `model`, `attempt` (`2` for the first retry), `outcome` (`success`, `transient`, `rejected`); marked as an error on failure. One span per attempt, so fallbacks and retries appear as siblings. |

The request span covers the time until the response starts, as in the metrics;
for a stream, `provider.call` ends at the first chunk. Probes (`/health`,
`/ready`, `/metrics`) are never traced.

- **Joining a caller's trace.** An incoming W3C `traceparent` is continued:
  the request span becomes a child of the caller's span, and the caller's
  sampling decision is followed, so a caller that did not sample is not traced
  here. New traces are sampled at `sample_ratio`. `traceparent` is not
  forwarded to providers.
- **Finding a trace from a log line.** Log lines carry `request_id`, which is
  an attribute on the request span, so search your tracing backend for it.
- **Content stays out.** See [Security notes](#security-notes).
- **Failure and shutdown.** Spans are batched and sent in the background; an
  unreachable collector never affects requests, and shutdown waits at most 5
  seconds to send what is left. The standard `OTEL_BSP_*` batch settings apply
  (for example `OTEL_BSP_SCHEDULE_DELAY`, in milliseconds, default `5000`).
- **Not measured.** The cost of tracing on the request path has not been
  benchmarked; lower `sample_ratio` if it matters for your load.

## API reference

### Endpoints

| Endpoint | Auth | Description |
|---|---|---|
| `GET /health` | none | Liveness probe. Returns `{"status":"ok"}`. |
| `GET /ready` | none | Readiness probe: `200` when the gateway can take traffic, `503` otherwise; see [Observability](#observability). |
| `GET /metrics` | metrics key, if set | Prometheus metrics. Exists only when `[metrics]` is configured. |
| `POST /v1/chat/completions` | gateway key | OpenAI chat completions, streaming or not. |
| `GET /v1/models` | gateway key | Models the caller may use; see [Model aliases and access](#model-aliases-and-access). |
| `GET /admin/usage` | admin key | Usage totals. Exists only when `[usage]` and `[admin]` are configured. |

Authenticate with `Authorization: Bearer <key>`.

### Headers

| Header | Direction | Meaning |
|---|---|---|
| `X-Request-Id` | request, response | Optional on requests (short, letters, digits, `-`, `_`, `.`); otherwise generated. Returned on every response and attached to every log line for the request. |
| `X-Gateway-Cache` | request | `on` or `off` to override the cache policy for this request. Any other value is a `400`. |
| `X-Gateway-Cache` | response | `hit` or `miss`, when the cache is enabled. |
| `X-Gateway-Provider` | response | Name of the provider that produced the answer (for a cache hit, the one that originally did). |
| `Retry-After` | response | Seconds to wait, on `429`. |

### Errors

Errors use the OpenAI JSON shape, `{"error": {"message", "type", ...}}`.

| Status | `error.type` | When |
|---|---|---|
| `400` | `invalid_request_error` | Malformed request, tool calling or unsupported content, `n` above 1, or a provider rejected it (`400`/`422`). |
| `401` | `authentication_error` | Missing or unknown API key. |
| `403` | `permission_error` | The client's `allowed_models` does not include the requested model. |
| `404` | `model_not_found` | No provider serves the model, or a provider reports it unknown. |
| `413` | `invalid_request_error` | Request body larger than `max_body_bytes`. |
| `429` | `rate_limit_error` | Client over its rate limit. |
| `500` | `internal_error` | Unexpected gateway failure (details are in the logs only). |
| `502` | `upstream_error` | Every provider failed, or the gateway's own provider key was refused. |
| `504` | `timeout_error` | The request exceeded `request_timeout_secs`. |

An error that occurs after a stream has started cannot change the HTTP
status, so it is sent as a final `data:` event with the same error shape and
the stream ends without `[DONE]`.

## Operations

### Logs

Logs are JSON, one object per line on stdout. Set `log_format = "text"` for
readable lines during development, and `RUST_LOG` to change the level
(default `info`). Every request gets an id, which is returned in the
`X-Request-Id` response header. Every line logged while handling the request
carries it, together with the client once known, in the `span` object:

```json
{"timestamp":"2026-12-02T10:00:00Z","level":"INFO","message":"request completed","method":"POST","path":"/v1/chat/completions","status":200,"latency_ms":412,"target":"gateway_server::middleware","span":{"request_id":"7b0c...","client":"resume-tailor","name":"request"}}
```

`latency_ms` is the time until the response starts; a stream keeps flowing
after that. `/health`, `/ready` and `/metrics` are logged only at `debug`, so
probes and scrapes do not fill the log.

### Limits and timeouts

| Setting (`[server]`) | Default | Meaning |
|---|---|---|
| `max_body_bytes` | 4 MiB | Larger bodies get `413`. Checked after authentication, so unauthenticated callers get `401` and their body is never read. |
| `request_timeout_secs` | 120 | Limit on handling a request up to its first response byte: body read, cache, every provider attempt including fallbacks, and the wait for the first stream chunk. Over it: `504`. Keep it above the sum of the `timeout_secs` of the providers in your longest fallback chain. |
| `stream_idle_timeout_secs` | 60 | A stream that sends nothing for this long is cut off with an error event and its upstream request is dropped. A healthy stream may run as long as it needs. |
| `shutdown_timeout_secs` | 30 | See below. |

### Graceful shutdown

On `SIGTERM` or Ctrl-C the gateway stops accepting connections and lets
in-flight requests, streams included, finish. After `shutdown_timeout_secs`
whatever is still running is dropped and the process exits, so a stuck request
cannot block a deploy. Queued usage records are written out before the process
exits. Set your orchestrator's termination grace period a little above that
value.

### Docker

```bash
docker build -t llm-gateway .

docker run --rm -p 8080:8080 \
  -v "$PWD/config.toml:/etc/gateway/config.toml:ro" \
  -v gateway-data:/data \
  -e GW_KEY_RESUME_TAILOR -e OPENAI_API_KEY -e GW_ADMIN_KEY \
  llm-gateway
```

Pass one `-e` per `api_key_env` named in your config. The image is built in
two stages and runs the binary on `gcr.io/distroless/cc-debian12:nonroot`: no
shell, non-root user. In the config, listen on `0.0.0.0:8080` and keep the
SQLite database on the volume (`sqlite_path = "/data/gateway.db"`; the working
directory is `/data`, so a relative path lands there too).

Distroless has no shell or `curl`, so use your orchestrator's HTTP probes
(`GET /health` for liveness, `GET /ready` for readiness) rather than a Docker
`HEALTHCHECK`. `config.example.toml` is
included in the image at `/etc/gateway/config.example.toml`.

## Security notes

- **Keys stay in the environment.** The config file holds only variable names.
  Client keys and the admin key are compared in constant time. Do not commit
  `.env` files or `gateway.db`.
- **The admin key is separate.** `GET /admin/usage` covers every client, so it
  has its own key, and startup fails if it equals any client key.
- **Metrics reveal usage.** `/metrics` shows each client's traffic, tokens and
  spend. Set `[metrics] api_key_env` (it must differ from every client key) or
  keep the endpoint on a private network; without a key the gateway warns at
  startup. Labels never include prompts, keys or the requested model name.
- **Traces carry no content.** Exported spans hold the request id, client,
  route, status, provider, model name, attempt number and outcome, never
  prompts, responses, keys or provider error text, and log lines are not
  exported (their text can quote a prompt). Backends are usually third parties,
  so keep it that way if you add attributes. Export headers (such as a
  backend API key) come from an environment variable, like every other secret.
- **Authentication comes first.** Unauthenticated requests are rejected before
  the body is read or any other work is done.
- **Logs.** The gateway does not log prompts or responses. Provider error
  messages are logged and can, in rare cases, quote part of a request; redacted
  values appear in them only as placeholders.
- **Redaction limits.** See [PII redaction](#pii-redaction): detection is
  pattern based and covers message content only.
- **Single-process state.** The rate limiter, cache and circuit breaker live in
  memory, so they reset on restart and are not shared between instances. Usage
  still queued when the process is killed abruptly (not a clean shutdown) is lost.

## Architecture

A Cargo workspace with a strict dependency direction: `gateway-core` depends on
nothing internal, `gateway-providers` and `gateway-policies` depend on core,
and `gateway-server` depends on all three.

| Crate | Responsibility |
|---|---|
| `gateway-core` | Domain types, the traits for every stage, and the request pipeline. No I/O crates. |
| `gateway-providers` | OpenAI, Anthropic and Ollama adapters and the shared streaming engine. |
| `gateway-policies` | Authentication, routing, rate limiting, redaction, cache, pricing and the SQLite usage store. |
| `gateway-server` | The axum application: config, routes, middleware, and the composition root in `main.rs`. |

Every stage (provider, router, rate limiter, redactor, cache, pricing, usage
sink) sits behind a trait in `gateway-core` and is used as `Arc<dyn Trait>`;
concrete types are constructed only in `main.rs`. New behaviour is added with
a new trait implementation rather than by editing the pipeline. The full
design is in [`docs/SPEC.md`](docs/SPEC.md).

## Development

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --workspace
```

All three must pass before a change is committed. Tests never call real
providers: unit tests sit next to the code, and the end-to-end tests in
`tests/` start the real binary against `wiremock` upstreams using the fixtures
in `tests/fixtures/`.

Changes are made on a branch from `main` (one change per branch and pull
request). Keep this README and `config.example.toml` in step with behaviour
and configuration changes.
