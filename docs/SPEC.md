# LLM Gateway — Development Spec

A small, fast, self-hosted proxy written in Rust that sits between applications and LLM providers. Apps point their OpenAI SDK base URL at the gateway; the gateway adds rate limiting, PII redaction, response caching, cost tracking and provider fallback — without the apps changing any code.

---

## 1. Goals and non-goals

**Goals**
- OpenAI-compatible HTTP API (`POST /v1/chat/completions`), streaming and non-streaming.
- Pluggable providers: OpenAI, Anthropic, Ollama (local).
- Pluggable policy stages: rate limit, PII redaction/restore, cache, usage metering.
- Ordered fallback across providers when one fails.
- Single static binary, configured by one TOML file.
- Every stage behind a trait so it can be swapped or disabled independently.

**Non-goals (v1)**
- Admin web UI (a JSON `/admin/usage` endpoint is enough).
- Embeddings, images, audio, tool-calling translation between providers (pass through only where formats already match).
- Distributed cache / multi-node rate limiting (in-process only; traits leave room for Redis later).
- Multi-tenant billing.

---

## 2. Request flow

```
Client (OpenAI SDK)
   │  POST /v1/chat/completions   Authorization: Bearer <gateway-key>
   ▼
[Auth]            gateway API key → ClientId (from config)
[Rate limiter]    token bucket per ClientId            → 429 on reject
[PII redactor]    mask emails/phones/etc → <EMAIL_1>  (keeps restore map)
[Cache lookup]    hit → skip to response stages
   ▼
[Router]          ordered candidate providers for the requested model
   ▼
[Provider adapter] OpenAI | Anthropic | Ollama  (translate to/from canonical types)
   │   on retryable failure → next candidate
   ▼
[PII restore]     swap placeholders back to originals
[Cache store]     only for cacheable requests
[Usage meter]     tokens × price table → SQLite
   ▼
Client
```

---

## 3. Workspace layout

```
llm-gateway/
├── Cargo.toml                  # [workspace]
├── config.example.toml
├── crates/
│   ├── gateway-core/           # domain types + traits ONLY. No axum, no reqwest, no sqlx.
│   │   └── src/{lib.rs, types.rs, traits.rs, error.rs, pipeline.rs}
│   ├── gateway-providers/      # LlmProvider impls
│   │   └── src/{openai.rs, anthropic.rs, ollama.rs, http.rs}
│   ├── gateway-policies/       # RateLimiter, Redactor, ResponseCache, UsageSink, RoutingPolicy impls
│   │   └── src/{rate_limit.rs, redact.rs, cache.rs, usage_sqlite.rs, routing.rs}
│   └── gateway-server/         # axum app, config loading, composition root (main.rs)
│       └── src/{main.rs, config.rs, routes.rs, sse.rs, admin.rs}
└── tests/                      # end-to-end tests against wiremock providers
```

**Dependency rule:** `core` depends on nothing internal. `providers` and `policies` depend on `core`. `server` depends on all three and is the only place concrete types are constructed (composition root).

**Suggested crates:** `tokio`, `axum`, `reqwest` (rustls), `serde`/`serde_json`, `async-trait`, `thiserror`, `tracing` + `tracing-subscriber`, `governor`, `moka` (future feature), `sqlx` (sqlite, runtime-tokio), `regex`, `sha2`, `toml`, `futures`, `eventsource-stream` or hand-rolled SSE parser. Dev: `wiremock`, `insta` (optional), `tokio-test`.

---

## 4. Core domain types (`gateway-core::types`)

Canonical, provider-neutral shapes. The OpenAI wire format is the external contract; adapters translate to/from these.

```rust
pub struct ClientId(pub String);

pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stream: bool,
    pub extra: serde_json::Map<String, serde_json::Value>, // passthrough of unknown fields
}

pub struct Message { pub role: Role, pub content: String }
pub enum Role { System, User, Assistant }

pub struct ChatResponse {
    pub id: String,
    pub model: String,
    pub provider: String,
    pub content: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

pub struct Usage { pub prompt_tokens: u32, pub completion_tokens: u32 }

pub struct UsageRecord {
    pub client: ClientId,
    pub provider: String,
    pub model: String,
    pub usage: Usage,
    pub cost_usd: f64,
    pub cache_hit: bool,
    pub latency_ms: u64,
    pub at: chrono::DateTime<chrono::Utc>,
}

/// Placeholder → original value, produced by redaction, consumed by restore.
pub struct Redacted { pub text: String, pub map: RedactionMap }

pub struct CacheKey(pub [u8; 32]); // SHA-256
```

Streaming: `type ChatStream = Pin<Box<dyn Stream<Item = Result<ChatChunk, ProviderError>> + Send>>;`

---

## 5. Traits (`gateway-core::traits`)

Each trait has exactly one responsibility. All are object-safe and used as `Arc<dyn Trait>`.

```rust
#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    fn supports_model(&self, model: &str) -> bool;
    async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError>;
    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError>;
}

pub trait RoutingPolicy: Send + Sync {
    /// Ordered list: first is preferred, the rest are fallbacks.
    fn candidates(&self, req: &ChatRequest) -> Vec<Arc<dyn LlmProvider>>;
}

pub trait RateLimiter: Send + Sync {
    fn check(&self, client: &ClientId) -> Result<(), RateLimited>;
}

pub trait Redactor: Send + Sync {
    fn redact(&self, text: &str) -> Redacted;
    fn restore(&self, text: &str, map: &RedactionMap) -> String;
}

#[async_trait]
pub trait ResponseCache: Send + Sync {
    async fn get(&self, key: &CacheKey) -> Option<ChatResponse>;
    async fn put(&self, key: CacheKey, resp: ChatResponse);
}

pub trait CacheKeyStrategy: Send + Sync {
    /// None = request is not cacheable.
    fn key_for(&self, req: &ChatRequest, client: &ClientId) -> Option<CacheKey>;
}

pub trait PricingTable: Send + Sync {
    fn cost_usd(&self, provider: &str, model: &str, usage: &Usage) -> f64;
}

#[async_trait]
pub trait UsageSink: Send + Sync {
    async fn record(&self, rec: UsageRecord) -> Result<(), UsageError>;
}
```

`gateway-core::pipeline::Gateway` holds `Arc<dyn …>` for each trait (`Option<…>` for stages that can be disabled) and implements the flow in §2. It contains no HTTP code.

---

## 6. Error handling

- One `GatewayError` enum (`thiserror`) in core; each trait has its own narrow error type that converts into it.
- `ProviderError` carries `retryable: bool` (timeouts, 429, 5xx = retryable; 400/401/404 = not). Router only falls back on retryable errors.
- `gateway-server` implements `IntoResponse` for `GatewayError`, mapping to OpenAI-style error JSON:

| Variant | HTTP | `error.type` |
|---|---|---|
| `Unauthorized` | 401 | `authentication_error` |
| `RateLimited { retry_after }` | 429 + `Retry-After` | `rate_limit_error` |
| `BadRequest(msg)` | 400 | `invalid_request_error` |
| `NoProviderForModel` | 404 | `model_not_found` |
| `AllProvidersFailed(Vec<…>)` | 502 | `upstream_error` |
| `Internal` | 500 | `internal_error` |

- No silent failures: every error is logged once with `tracing` at the point it is converted, with `request_id`, `client`, `provider`, `model`.
- Usage-sink failures must NOT fail the user's request — log at `warn` and continue (explicit, documented decision).
- No `unwrap()`/`expect()` outside tests and `main` startup.

---

## 7. Configuration (`config.example.toml`)

```toml
[server]
listen = "0.0.0.0:8080"

[[clients]]
id = "resume-tailor"
api_key_env = "GW_KEY_RESUME_TAILOR"     # keys come from env vars, never the file
rate_limit = { requests_per_minute = 60, burst = 10 }

[[providers]]
name = "openai"
kind = "openai"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
models = ["gpt-*"]
timeout_secs = 60

[[providers]]
name = "anthropic"
kind = "anthropic"
base_url = "https://api.anthropic.com"
api_key_env = "ANTHROPIC_API_KEY"
models = ["claude-*"]

[[providers]]
name = "ollama"
kind = "ollama"
base_url = "http://localhost:11434"
models = ["llama*", "qwen*"]

[routing]
# model glob → ordered provider list (first = primary)
rules = [
  { model = "claude-*", providers = ["anthropic"] },
  { model = "gpt-*",    providers = ["openai", "ollama"] },
]

[cache]
enabled = true
max_entries = 10_000
ttl_secs = 3600
only_deterministic = true   # cache only when temperature == 0 or header X-Gateway-Cache: on

[redaction]
enabled = true
patterns = ["email", "phone_in", "phone_intl", "credit_card", "pan_in"]
custom = [{ name = "EMPLOYEE_ID", regex = "EMP-\\d{6}" }]

[usage]
sqlite_path = "gateway.db"

[pricing]   # USD per 1M tokens — fill with current provider prices
"openai/gpt-4o-mini" = { input = 0.0, output = 0.0 }
"ollama/*"           = { input = 0.0, output = 0.0 }
```

Config is validated at startup; invalid config = clear error message + non-zero exit.

---

## 8. Build phases

One phase = one branch = one PR. Each PR must leave `main` runnable.

### Phase 1 — Pass-through proxy
- Workspace, core types/traits, `GatewayError`, axum server, config loading, auth by gateway API key.
- OpenAI adapter only; non-streaming and streaming (SSE pass-through).
- `GET /health`.
- **Done when:** `curl` and the official OpenAI Python/.NET SDK (with `base_url` pointed at the gateway) get correct responses, streamed and not; bad key → 401 JSON error.

### Phase 2 — Usage meter
- `PricingTable` from config, `UsageSink` on SQLite (`sqlx` migrations).
- For streaming, request usage via `stream_options: { include_usage: true }` and read it from the final chunk.
- `GET /admin/usage?client=&from=&to=` returns totals by client/provider/model.
- **Done when:** after N calls, `/admin/usage` totals match token counts in provider responses.

### Phase 3 — Response cache
- `moka` future cache with TTL; `CacheKeyStrategy` = SHA-256 of client + model + normalized messages + params.
- Only cache non-streaming responses in this phase. Response header `X-Gateway-Cache: hit|miss`.
- Cache hits are recorded in usage with `cache_hit = true`, cost 0.
- **Done when:** identical deterministic request twice → second is a hit, no upstream call (verified with wiremock call count).

### Phase 4 — Rate limiter
- `governor` keyed by `ClientId`, limits from config.
- **Done when:** burst + 1 requests → last one gets 429 with `Retry-After`.

### Phase 5 — PII redaction and restore
- Regex redactor; placeholders numbered per request (`<EMAIL_1>`, `<PHONE_1>`); same value → same placeholder within a request.
- Restore in non-streaming responses first, then streaming (see §9).
- **Done when:** upstream (wiremock) never receives the original values; client receives them restored.

### Phase 6 — Anthropic + Ollama adapters and fallback routing
- Translate canonical ↔ Anthropic Messages API (system prompt is a top-level field there) and ↔ Ollama chat API.
- Router uses glob rules; falls back only on retryable errors; response header `X-Gateway-Provider`.
- **Done when:** primary returns 503 → request succeeds on fallback; primary returns 400 → no fallback, error passed through.

### Phase 7 — Hardening
- Graceful shutdown, request timeouts, body size limit, `tracing` JSON logs with `request_id`, Dockerfile (multi-stage, distroless), README with quick start.

---

## 9. Streaming notes (the tricky part)

- **PII restore across chunks:** a placeholder like `<EMAIL_1>` can be split across SSE chunks. Use a small buffer: hold back any trailing text that could be the prefix of a placeholder (starts with `<` and no `>` yet, max length = longest placeholder) until the next chunk resolves it; flush on stream end.
- **Caching streams:** not in v1. (Later: tee the stream, assemble the full response, store on clean completion only.)
- **Fallback with streams:** only possible before the first chunk is sent to the client. After that, an upstream error is sent as an SSE error event and the stream closes.
- **Client disconnect:** drop the upstream request (cancellation via dropping the stream) so tokens aren't wasted.

---

## 10. Testing strategy

- **Unit tests** in each crate: redactor patterns and restore, cache-key normalization, pricing math, routing glob matching, error → HTTP mapping.
- **Provider adapters:** tested against `wiremock` servers with recorded JSON fixtures; no real API calls in CI.
- **End-to-end tests** (`tests/`): spin up the full axum app with wiremock upstreams; cover each phase's "Done when".
- **Quality gate before every commit:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`.
- CI: GitHub Actions running the same three commands.

---

## 11. Future ideas (not v1)

Redis-backed cache and rate limiter (new trait impls, no core changes) · semantic cache with embeddings · per-client budgets with hard cut-off · prompt/response audit log with retention · OpenTelemetry export · a .NET client library and sample ASP.NET app using the gateway.
