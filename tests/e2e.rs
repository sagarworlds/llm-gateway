//! End-to-end tests for Phase 1 (pass-through proxy) and Phase 2 (usage meter), Phase 3 (response cache) and Phase 4 (rate limiter) Phase 5 (PII redaction) and Phase 6 (more providers, fallback) Phase 7 (hardening) and observability.
//!
//! Each test starts the real `gateway-server` binary (so config loading and
//! the composition root are exercised) against a wiremock "OpenAI" upstream.
//! No real provider is ever called.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::process::{Child, Command};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const GATEWAY_KEY: &str = "gw-test-key";
const UPSTREAM_KEY: &str = "sk-upstream-test";
const ADMIN_KEY: &str = "admin-test-key";
const OTHER_KEY: &str = "gw-other-key";
const ANTHROPIC_KEY: &str = "sk-anthropic-test";
const METRICS_KEY: &str = "metrics-test-key";

const COMPLETION: &str = include_str!("fixtures/chat_completion.json");
const STREAM: &str = include_str!("fixtures/chat_stream.sse");
const STREAM_TRUNCATED: &str = include_str!("fixtures/chat_stream_truncated.sse");
const ERROR_503: &str = include_str!("fixtures/upstream_error_503.json");

/// A running gateway process, killed (and its config removed) on drop.
struct TestGateway {
    base: String,
    config_path: PathBuf,
    /// Extra files to delete on drop (the usage database and its WAL files).
    scratch_files: Vec<PathBuf>,
    _child: Child,
    http: reqwest::Client,
}

impl Drop for TestGateway {
    fn drop(&mut self) {
        // Best effort: the temp config holds no secrets (keys come from env).
        let _ = std::fs::remove_file(&self.config_path);
        for file in &self.scratch_files {
            let _ = std::fs::remove_file(file);
        }
    }
}

fn config_toml(listen: &str, upstream: &str, client_extra: &str, extra: &str) -> String {
    format!(
        r#"
[server]
listen = "{listen}"

[[clients]]
id = "test-client"
api_key_env = "GW_TEST_KEY"
{client_extra}

[[providers]]
name = "openai"
kind = "openai"
base_url = "{upstream}/v1"
api_key_env = "GW_TEST_UPSTREAM_KEY"
models = ["gpt-*"]
timeout_secs = 5
{extra}
"#
    )
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn write_config_text(text: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("gw-e2e-{}.toml", uuid::Uuid::new_v4()));
    std::fs::write(&path, text).expect("write config");
    path
}

fn write_config(listen: &str, upstream: &str, client_extra: &str, extra: &str) -> PathBuf {
    write_config_text(&config_toml(listen, upstream, client_extra, extra))
}

fn gateway_command(config: &PathBuf) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gateway-server"));
    cmd.arg(config)
        .env("GW_TEST_KEY", GATEWAY_KEY)
        .env("GW_TEST_UPSTREAM_KEY", UPSTREAM_KEY)
        .env("GW_TEST_ADMIN_KEY", ADMIN_KEY)
        .env("GW_TEST_KEY_OTHER", OTHER_KEY)
        .env("GW_TEST_ANTHROPIC_KEY", ANTHROPIC_KEY)
        .env("GW_TEST_METRICS_KEY", METRICS_KEY)
        .env("GW_TEST_OTLP_HEADERS", "x-test-token=otlp-secret-token")
        // Export spans almost immediately instead of every 5 seconds.
        .env("OTEL_BSP_SCHEDULE_DELAY", "100")
        .env("RUST_LOG", "warn")
        .kill_on_drop(true)
        .stdin(Stdio::null());
    cmd
}

async fn start_gateway(upstream: &MockServer) -> TestGateway {
    start_gateway_with(upstream, "", vec![]).await
}

/// Starts a gateway with usage metering, an admin key and prices:
/// 1.0 USD / 1M input tokens, 2.0 USD / 1M output tokens for `gpt-4o-mini`.
async fn start_metered_gateway(upstream: &MockServer) -> TestGateway {
    start_metered_gateway_with(upstream, "").await
}

/// Like [`start_metered_gateway`], plus extra config sections (e.g. `[cache]`).
async fn start_metered_gateway_with(upstream: &MockServer, more_config: &str) -> TestGateway {
    let db = std::env::temp_dir().join(format!("gw-e2e-{}.db", uuid::Uuid::new_v4()));
    let extra = format!(
        r#"
[usage]
sqlite_path = "{}"

[admin]
api_key_env = "GW_TEST_ADMIN_KEY"

[pricing]
"openai/gpt-4o-mini" = {{ input = 1.0, output = 2.0 }}
{more_config}
"#,
        db.display()
    );
    let scratch = ["", "-wal", "-shm"]
        .iter()
        .map(|suffix| PathBuf::from(format!("{}{suffix}", db.display())))
        .collect();
    start_gateway_with(upstream, &extra, scratch).await
}

async fn start_gateway_with(
    upstream: &MockServer,
    extra_config: &str,
    scratch_files: Vec<PathBuf>,
) -> TestGateway {
    start_gateway_full(upstream, "", extra_config, scratch_files).await
}

/// `client_extra` is added to the `test-client` entry (e.g. a `rate_limit`);
/// `extra_config` is appended after the provider (extra tables, more clients).
async fn start_gateway_full(
    upstream: &MockServer,
    client_extra: &str,
    extra_config: &str,
    scratch_files: Vec<PathBuf>,
) -> TestGateway {
    start_gateway_text(
        |listen| config_toml(listen, &upstream.uri(), client_extra, extra_config),
        scratch_files,
    )
    .await
}

/// Starts a gateway from a complete config; `make_config` receives the
/// `host:port` it must listen on.
async fn start_gateway_text(
    make_config: impl FnOnce(&str) -> String,
    scratch_files: Vec<PathBuf>,
) -> TestGateway {
    start_gateway_text_env(make_config, scratch_files, &[]).await
}

/// Like [`start_gateway_text`], with environment variables that override the
/// default test keys (e.g. a key stored with a trailing newline).
async fn start_gateway_text_env(
    make_config: impl FnOnce(&str) -> String,
    scratch_files: Vec<PathBuf>,
    envs: &[(&str, &str)],
) -> TestGateway {
    let listen = format!("127.0.0.1:{}", free_port());
    let config_path = write_config_text(&make_config(&listen));
    let child = gateway_command(&config_path)
        .envs(envs.iter().copied())
        .spawn()
        .expect("spawn gateway binary");
    let gw = TestGateway {
        base: format!("http://{listen}"),
        config_path,
        scratch_files,
        _child: child,
        http: reqwest::Client::new(),
    };
    for _ in 0..100 {
        if gw
            .http
            .get(format!("{}/health", gw.base))
            .send()
            .await
            .is_ok()
        {
            return gw;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("gateway did not become healthy within 10s");
}

impl TestGateway {
    async fn chat(&self, key: Option<&str>, body: Value) -> reqwest::Response {
        self.chat_with_headers(key, &[], body).await
    }

    async fn chat_with_headers(
        &self,
        key: Option<&str>,
        headers: &[(&str, &str)],
        body: Value,
    ) -> reqwest::Response {
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&body);
        if let Some(key) = key {
            req = req.bearer_auth(key);
        }
        for (name, value) in headers {
            req = req.header(*name, *value);
        }
        req.send().await.expect("gateway reachable")
    }
}

impl TestGateway {
    async fn admin_usage(&self, key: Option<&str>, query: &str) -> reqwest::Response {
        let mut req = self.http.get(format!("{}/admin/usage{query}", self.base));
        if let Some(key) = key {
            req = req.bearer_auth(key);
        }
        req.send().await.expect("gateway reachable")
    }
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": "Say hello" }],
        "stream": stream,
    })
}

fn json_response(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body.as_bytes().to_vec(), "application/json")
}

fn sse_response(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body.as_bytes().to_vec(), "text/event-stream")
}

/// Payloads of every `data:` line in an SSE body.
fn sse_data(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(|d| d.trim().to_owned())
        .collect()
}

async fn mock_upstream_chat(upstream: &MockServer, response: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(response)
        .mount(upstream)
        .await;
}

#[tokio::test]
async fn health_endpoint_needs_no_auth() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;

    let resp = gw
        .http
        .get(format!("{}/health", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.json::<Value>().await.unwrap(),
        json!({ "status": "ok" })
    );
}

#[tokio::test]
async fn requests_for_more_than_one_choice_get_400_and_never_reach_upstream() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(json_response(COMPLETION))
        .expect(1) // only the `n: 1` control request below
        .mount(&upstream)
        .await;
    let gw = start_gateway(&upstream).await;

    // Regression: streaming `n: 2` came back as one garbled message.
    for stream in [true, false] {
        let mut body = chat_body(stream);
        body["n"] = json!(2);
        let resp = gw.chat(Some(GATEWAY_KEY), body).await;
        assert_eq!(resp.status(), 400, "stream = {stream}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("`n`"));
    }

    let mut control = chat_body(false);
    control["n"] = json!(1);
    let resp = gw.chat(Some(GATEWAY_KEY), control).await;
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn keys_with_trailing_whitespace_in_the_environment_still_work() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        // The upstream key must reach the provider without the newline.
        .and(header(
            "authorization",
            format!("Bearer {UPSTREAM_KEY}").as_str(),
        ))
        .respond_with(json_response(COMPLETION))
        .expect(1)
        .mount(&upstream)
        .await;
    let gw = start_gateway_text_env(
        |listen| config_toml(listen, &upstream.uri(), "", ""),
        vec![],
        &[
            ("GW_TEST_KEY", &format!("{GATEWAY_KEY}\n")),
            ("GW_TEST_UPSTREAM_KEY", &format!("{UPSTREAM_KEY} \n")),
        ],
    )
    .await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn bad_or_missing_key_gets_401_json_and_never_reaches_upstream() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(json_response(COMPLETION))
        .expect(0)
        .mount(&upstream)
        .await;
    let gw = start_gateway(&upstream).await;

    for key in [Some("wrong-key"), None] {
        let resp = gw.chat(key, chat_body(false)).await;
        assert_eq!(resp.status(), 401, "key = {key:?}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");
        assert!(body["error"]["message"].is_string());
    }
    // `expect(0)` is verified when `upstream` is dropped.
}

#[tokio::test]
async fn non_streaming_request_is_proxied_with_upstream_credentials() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        // The upstream key replaces the gateway key, and unknown fields pass through.
        .and(header(
            "authorization",
            format!("Bearer {UPSTREAM_KEY}").as_str(),
        ))
        .and(body_partial_json(json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "Say hello" }],
            "temperature": 0.2,
            "top_p": 0.3,
        })))
        .respond_with(json_response(COMPLETION))
        .expect(1)
        .mount(&upstream)
        .await;
    let gw = start_gateway(&upstream).await;

    let mut body = chat_body(false);
    body["temperature"] = json!(0.2);
    body["top_p"] = json!(0.3);
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["id"], "chatcmpl-fixture-1");
    assert_eq!(body["model"], "gpt-4o-mini-2024-07-18");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello! How can I help?"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 9);
    assert_eq!(body["usage"]["completion_tokens"], 7);
    assert_eq!(body["usage"]["total_tokens"], 16);
}

#[tokio::test]
async fn streaming_request_is_passed_through_as_sse() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "stream": true,
            "stream_options": { "include_usage": true },
        })))
        .respond_with(sse_response(STREAM))
        .expect(1)
        .mount(&upstream)
        .await;
    let gw = start_gateway(&upstream).await;

    let mut body = chat_body(true);
    body["stream_options"] = json!({ "include_usage": true });
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    assert_eq!(resp.status(), 200);
    let content_type = resp.headers()["content-type"].to_str().unwrap().to_owned();
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );

    let events = sse_data(&resp.text().await.unwrap());
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).expect("chunk is JSON"))
        .collect();
    assert!(chunks
        .iter()
        .all(|c| c["object"] == "chat.completion.chunk"));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");

    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "Hello there");

    let finish: Vec<_> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .collect();
    assert_eq!(finish, ["stop"]);

    let last = chunks.last().unwrap();
    assert_eq!(last["choices"].as_array().map(Vec::len), Some(0));
    assert_eq!(last["usage"]["prompt_tokens"], 5);
    assert_eq!(last["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn truncated_upstream_stream_ends_with_error_event_and_no_done() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, sse_response(STREAM_TRUNCATED)).await;
    let gw = start_gateway(&upstream).await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 200);

    let events = sse_data(&resp.text().await.unwrap());
    assert!(!events.iter().any(|e| e == "[DONE]"), "{events:?}");
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "upstream_error");
    // The partial content that did arrive was still delivered first.
    let first: Value = serde_json::from_str(&events[0]).unwrap();
    assert_eq!(first["choices"][0]["delta"]["content"], "Partial");
}

#[tokio::test]
async fn upstream_failure_maps_to_502_upstream_error() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(
        &upstream,
        ResponseTemplate::new(503).set_body_raw(ERROR_503.as_bytes().to_vec(), "application/json"),
    )
    .await;
    let gw = start_gateway(&upstream).await;

    for stream in [false, true] {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(stream)).await;
        assert_eq!(resp.status(), 502, "stream = {stream}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "upstream_error");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("overloaded"), "{message}");
        assert!(!message.contains(UPSTREAM_KEY));
    }
}

#[tokio::test]
async fn upstream_url_is_not_exposed_to_clients_but_is_logged_once() {
    // Nothing listens on this port, so every call fails at connect time. The
    // path and query stand in for internal topology and a token in `base_url`.
    let dead = format!(
        "http://127.0.0.1:{}/internal-path?token=abc123",
        free_port()
    );
    let gw = spawn_captured(|listen| config_toml(listen, &dead, "", ""), "warn").await;
    let http = reqwest::Client::new();

    for stream in [false, true] {
        let resp = http
            .post(format!("{}/v1/chat/completions", gw.base))
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(stream))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 502, "stream = {stream}");
        let text = resp.text().await.unwrap();
        for secret in ["127.0.0.1", "internal-path", "abc123", "http://"] {
            assert!(!text.contains(secret), "client saw `{secret}`: {text}");
        }
        let body: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["error"]["type"], "upstream_error");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("`openai`"), "{message}");
        assert!(message.contains("connect"), "{message}");
    }

    // The detail stays in the server log: one "provider call failed" line per
    // failed attempt (two requests, one attempt each), each carrying the URL.
    let logs = gw.kill().await;
    let with_url = logs.lines().filter(|l| l.contains("internal-path")).count();
    assert_eq!(with_url, 2, "logs were: {logs}");
}

#[tokio::test]
async fn unknown_model_returns_404_model_not_found() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;

    let mut body = chat_body(false);
    body["model"] = json!("claude-3-opus");
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    assert_eq!(resp.status(), 404);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "model_not_found");
}

#[tokio::test]
async fn malformed_requests_return_400_invalid_request_error() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;

    let not_json = gw
        .http
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(GATEWAY_KEY)
        .header("content-type", "application/json")
        .body("{ nope")
        .send()
        .await
        .unwrap();
    let empty_messages = gw
        .chat(
            Some(GATEWAY_KEY),
            json!({ "model": "gpt-4o-mini", "messages": [] }),
        )
        .await;

    for resp in [not_json, empty_messages] {
        assert_eq!(resp.status(), 400);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }
}

#[tokio::test]
async fn invalid_config_exits_non_zero_with_clear_message() {
    let config = write_config("127.0.0.1:0", "http://127.0.0.1:1", "", "");
    let output = gateway_command(&config)
        .env_remove("GW_TEST_KEY")
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("GW_TEST_KEY"), "stderr was: {stderr}");
}

// ---- Phase 2: usage meter ------------------------------------------------

/// Token counts in the fixtures: non-streaming 9 in / 7 out, streaming 5 in / 2 out.
async fn mock_metered_upstream(upstream: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "stream": false })))
        .respond_with(json_response(COMPLETION))
        .mount(upstream)
        .await;
    // The gateway must ask for usage itself, even if the client did not.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "stream": true,
            "stream_options": { "include_usage": true },
        })))
        .respond_with(sse_response(STREAM))
        .mount(upstream)
        .await;
}

async fn totals(gw: &TestGateway, query: &str) -> Vec<Value> {
    let resp = gw.admin_usage(Some(ADMIN_KEY), query).await;
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    body["totals"].as_array().expect("totals array").clone()
}

#[tokio::test]
async fn admin_usage_totals_match_provider_token_counts() {
    let upstream = MockServer::start().await;
    mock_metered_upstream(&upstream).await;
    let gw = start_metered_gateway(&upstream).await;

    // N = 5 calls: 3 non-streaming, 1 streaming without stream_options, and
    // 1 streaming where the client itself asks for usage.
    for _ in 0..3 {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap();
    }
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 200);
    resp.text().await.unwrap();
    let mut with_usage = chat_body(true);
    with_usage["stream_options"] = json!({ "include_usage": true });
    gw.chat(Some(GATEWAY_KEY), with_usage)
        .await
        .text()
        .await
        .unwrap();

    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    let row = &rows[0];
    assert_eq!(row["client"], "test-client");
    assert_eq!(row["provider"], "openai");
    // Recorded under the requested model, not the dated name the upstream echoes.
    assert_eq!(row["model"], "gpt-4o-mini");
    assert_eq!(row["requests"], 5);
    assert_eq!(row["prompt_tokens"], 3 * 9 + 2 * 5);
    assert_eq!(row["completion_tokens"], 3 * 7 + 2 * 2);
    assert_eq!(row["total_tokens"], 62);
    assert_eq!(row["cache_hits"], 0);
    // (37 * 1.0 + 25 * 2.0) / 1M
    let cost = row["cost_usd"].as_f64().unwrap();
    assert!((cost - 87e-6).abs() < 1e-12, "cost was {cost}");
}

#[tokio::test]
async fn stream_usage_chunk_is_hidden_unless_the_client_asked() {
    let upstream = MockServer::start().await;
    mock_metered_upstream(&upstream).await;
    let gw = start_metered_gateway(&upstream).await;

    let chunk_events = |body: String| -> Vec<Value> {
        sse_data(&body)
            .into_iter()
            .filter(|e| e != "[DONE]")
            .map(|e| serde_json::from_str(&e).unwrap())
            .collect()
    };

    let plain = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    let plain = chunk_events(plain.text().await.unwrap());
    assert!(plain.iter().all(|c| c.get("usage").is_none()), "{plain:?}");
    assert!(plain
        .iter()
        .all(|c| !c["choices"].as_array().unwrap().is_empty()));

    let mut body = chat_body(true);
    body["stream_options"] = json!({ "include_usage": true });
    let asked = gw.chat(Some(GATEWAY_KEY), body).await;
    let asked = chunk_events(asked.text().await.unwrap());
    assert_eq!(asked.last().unwrap()["usage"]["prompt_tokens"], 5);
}

#[tokio::test]
async fn admin_usage_requires_the_admin_key() {
    let upstream = MockServer::start().await;
    let gw = start_metered_gateway(&upstream).await;

    // A client key must not read every client's usage.
    for key in [None, Some("wrong"), Some(GATEWAY_KEY)] {
        let resp = gw.admin_usage(key, "").await;
        assert_eq!(resp.status(), 401, "key = {key:?}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");
    }
    // The admin key is not a client key either.
    let resp = gw.chat(Some(ADMIN_KEY), chat_body(false)).await;
    assert_eq!(resp.status(), 401);
}

#[tokio::test]
async fn admin_usage_authenticates_before_parsing_the_query() {
    let upstream = MockServer::start().await;
    let gw = start_metered_gateway(&upstream).await;

    // Regression: a malformed query used to get a plain-text 400 before the
    // key was even checked.
    let malformed = "?client=a&client=b";
    for key in [None, Some("wrong"), Some(GATEWAY_KEY)] {
        let resp = gw.admin_usage(key, malformed).await;
        assert_eq!(resp.status(), 401, "key = {key:?}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");
    }

    // With the admin key the same query is a 400 in the OpenAI error shape.
    let resp = gw.admin_usage(Some(ADMIN_KEY), malformed).await;
    assert_eq!(resp.status(), 400);
    let content_type = resp.headers()["content-type"].to_str().unwrap().to_owned();
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}"
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"].is_string());
}

#[tokio::test]
async fn admin_usage_filters_by_client_and_time() {
    let upstream = MockServer::start().await;
    mock_metered_upstream(&upstream).await;
    let gw = start_metered_gateway(&upstream).await;
    gw.chat(Some(GATEWAY_KEY), chat_body(false))
        .await
        .text()
        .await
        .unwrap();

    // Spec example shape: empty parameters mean "no filter".
    assert_eq!(totals(&gw, "?client=&from=&to=").await.len(), 1);
    assert_eq!(totals(&gw, "?client=test-client").await.len(), 1);
    assert!(totals(&gw, "?client=someone-else").await.is_empty());
    assert!(totals(&gw, "?from=2999-01-01").await.is_empty());
    assert!(totals(&gw, "?to=2000-01-01").await.is_empty());
    assert_eq!(totals(&gw, "?from=2000-01-01&to=2999-01-01").await.len(), 1);

    let resp = gw.admin_usage(Some(ADMIN_KEY), "?from=not-a-date").await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn admin_endpoint_is_absent_without_usage_config() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;

    let resp = gw.admin_usage(Some(ADMIN_KEY), "").await;
    assert_eq!(resp.status(), 404);
}

// ---- Phase 3: response cache ---------------------------------------------

const CACHE_CONFIG: &str = "[cache]\nmax_entries = 100\nttl_secs = 60\n";

fn deterministic_body(stream: bool) -> Value {
    let mut body = chat_body(stream);
    body["temperature"] = json!(0);
    body
}

fn cache_header(resp: &reqwest::Response) -> Option<String> {
    resp.headers()
        .get("x-gateway-cache")
        .map(|v| v.to_str().unwrap().to_owned())
}

async fn upstream_calls(upstream: &MockServer) -> usize {
    upstream.received_requests().await.unwrap().len()
}

async fn cached_gateway(upstream: &MockServer) -> TestGateway {
    start_gateway_with(upstream, CACHE_CONFIG, vec![]).await
}

#[tokio::test]
async fn identical_deterministic_request_is_served_from_cache_the_second_time() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = cached_gateway(&upstream).await;

    let first = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(first.status(), 200);
    assert_eq!(cache_header(&first).as_deref(), Some("miss"));
    let first_body: Value = first.json().await.unwrap();

    let second = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(second.status(), 200);
    assert_eq!(cache_header(&second).as_deref(), Some("hit"));
    let second_body: Value = second.json().await.unwrap();

    assert_eq!(first_body["choices"], second_body["choices"]);
    assert_eq!(first_body["id"], second_body["id"]);
    assert_eq!(
        upstream_calls(&upstream).await,
        1,
        "second call must not reach upstream"
    );
}

#[tokio::test]
async fn different_requests_do_not_share_cache_entries() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = cached_gateway(&upstream).await;

    gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    let mut other = deterministic_body(false);
    other["max_tokens"] = json!(50);
    let resp = gw.chat(Some(GATEWAY_KEY), other).await;

    assert_eq!(cache_header(&resp).as_deref(), Some("miss"));
    assert_eq!(upstream_calls(&upstream).await, 2);
}

#[tokio::test]
async fn non_deterministic_requests_are_not_cached_unless_the_client_opts_in() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = cached_gateway(&upstream).await;

    let mut hot = chat_body(false);
    hot["temperature"] = json!(0.7);

    // Default policy: temperature > 0 is never cached.
    for _ in 0..2 {
        let resp = gw.chat(Some(GATEWAY_KEY), hot.clone()).await;
        assert_eq!(cache_header(&resp).as_deref(), Some("miss"));
    }
    assert_eq!(upstream_calls(&upstream).await, 2);

    // `X-Gateway-Cache: on` opts in: miss, then hit.
    let on = [("X-Gateway-Cache", "on")];
    let first = gw
        .chat_with_headers(Some(GATEWAY_KEY), &on, hot.clone())
        .await;
    let second = gw.chat_with_headers(Some(GATEWAY_KEY), &on, hot).await;
    assert_eq!(cache_header(&first).as_deref(), Some("miss"));
    assert_eq!(cache_header(&second).as_deref(), Some("hit"));
    assert_eq!(upstream_calls(&upstream).await, 3);
}

#[tokio::test]
async fn cache_off_header_skips_the_cache_for_a_deterministic_request() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = cached_gateway(&upstream).await;

    gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await; // warms the cache
    let off = [("X-Gateway-Cache", "off")];
    let resp = gw
        .chat_with_headers(Some(GATEWAY_KEY), &off, deterministic_body(false))
        .await;

    assert_eq!(cache_header(&resp).as_deref(), Some("miss"));
    assert_eq!(upstream_calls(&upstream).await, 2);
}

#[tokio::test]
async fn invalid_cache_header_is_a_400() {
    let upstream = MockServer::start().await;
    let gw = cached_gateway(&upstream).await;

    let bad = [("X-Gateway-Cache", "maybe")];
    let resp = gw
        .chat_with_headers(Some(GATEWAY_KEY), &bad, deterministic_body(false))
        .await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn streaming_responses_are_not_cached() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, sse_response(STREAM)).await;
    let gw = cached_gateway(&upstream).await;

    for _ in 0..2 {
        let resp = gw.chat(Some(GATEWAY_KEY), deterministic_body(true)).await;
        assert_eq!(resp.status(), 200);
        assert_eq!(cache_header(&resp).as_deref(), Some("miss"));
        resp.text().await.unwrap();
    }
    assert_eq!(upstream_calls(&upstream).await, 2);
}

#[tokio::test]
async fn failed_upstream_responses_are_not_cached() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(
        &upstream,
        ResponseTemplate::new(503).set_body_string(ERROR_503),
    )
    .await;
    let gw = cached_gateway(&upstream).await;

    for _ in 0..2 {
        let resp = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
        assert_eq!(resp.status(), 502);
    }
    assert_eq!(upstream_calls(&upstream).await, 2);
}

#[tokio::test]
async fn no_cache_header_when_caching_is_not_configured() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    let resp = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(cache_header(&resp), None);
}

#[tokio::test]
async fn cache_hits_are_recorded_in_usage_at_zero_cost() {
    let upstream = MockServer::start().await;
    mock_metered_upstream(&upstream).await;
    let gw = start_metered_gateway_with(&upstream, CACHE_CONFIG).await;

    // 1 miss + 2 hits of the same deterministic request.
    for _ in 0..3 {
        let resp = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap();
    }
    assert_eq!(upstream_calls(&upstream).await, 1);

    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    let row = &rows[0];
    assert_eq!(row["requests"], 3);
    assert_eq!(row["cache_hits"], 2);
    // Hits report the cached response's token counts but cost nothing, so the
    // total cost is that of the single upstream call: (9 * 1.0 + 7 * 2.0) / 1M.
    assert_eq!(row["prompt_tokens"], 27);
    assert_eq!(row["completion_tokens"], 21);
    let cost = row["cost_usd"].as_f64().unwrap();
    assert!((cost - 23e-6).abs() < 1e-12, "cost was {cost}");
}

// ---- Phase 4: rate limiter -----------------------------------------------

const BURST: usize = 3;

/// `test-client` may burst 3 requests, then is throttled; it refills at only
/// 1 request/minute, so nothing refills while a test runs. A second client,
/// `other`, has no limit.
async fn limited_gateway(upstream: &MockServer) -> TestGateway {
    start_gateway_full(
        upstream,
        &format!("rate_limit = {{ requests_per_minute = 1, burst = {BURST} }}"),
        "[[clients]]\nid = \"other\"\napi_key_env = \"GW_TEST_KEY_OTHER\"\n",
        vec![],
    )
    .await
}

async fn exhaust_burst(gw: &TestGateway) {
    for i in 0..BURST {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(resp.status(), 200, "request {i} is within the burst");
    }
}

#[tokio::test]
async fn burst_plus_one_requests_gets_429_with_retry_after() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = limited_gateway(&upstream).await;

    exhaust_burst(&gw).await;
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(resp.status(), 429);
    let retry_after: u64 = resp.headers()["retry-after"]
        .to_str()
        .unwrap()
        .parse()
        .expect("Retry-After is whole seconds");
    assert!(
        (1..=60).contains(&retry_after),
        "Retry-After was {retry_after}"
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "rate_limit_error");
    // The rejected request never reached the provider.
    assert_eq!(upstream_calls(&upstream).await, BURST);
}

#[tokio::test]
async fn streaming_requests_count_against_the_limit_too() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, sse_response(STREAM)).await;
    let gw = limited_gateway(&upstream).await;

    for _ in 0..BURST {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap();
    }
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 429);
}

#[tokio::test]
async fn limits_are_per_client_and_do_not_affect_health() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = limited_gateway(&upstream).await;

    exhaust_burst(&gw).await;
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        429
    );

    // Another client is unaffected (and has no limit of its own).
    for _ in 0..BURST + 2 {
        let resp = gw.chat(Some(OTHER_KEY), chat_body(false)).await;
        assert_eq!(resp.status(), 200);
    }
    let health = gw
        .http
        .get(format!("{}/health", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), 200);
}

#[tokio::test]
async fn unauthenticated_requests_do_not_consume_a_clients_allowance() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = limited_gateway(&upstream).await;

    for _ in 0..BURST + 2 {
        let resp = gw.chat(Some("wrong-key"), chat_body(false)).await;
        assert_eq!(resp.status(), 401);
    }
    exhaust_burst(&gw).await;
}

#[tokio::test]
async fn clients_without_a_rate_limit_are_never_throttled() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    for _ in 0..20 {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(resp.status(), 200);
    }
}

// ---- Phase 5: PII redaction ----------------------------------------------

const REDACTION_CONFIG: &str = r#"
[redaction]
custom = [{ name = "EMPLOYEE_ID", regex = "EMP-\\d{6}" }]
"#;

const EMAIL: &str = "alice.smith@example.com";
const OTHER_EMAIL: &str = "bob@example.org";
const PHONE: &str = "+91 98765 43210";
const CARD: &str = "4111 1111 1111 1111";
const PAN: &str = "ABCDE1234F";
const EMPLOYEE: &str = "EMP-123456";

/// Every sensitive value used in these tests.
const SECRETS: [&str; 6] = [EMAIL, OTHER_EMAIL, PHONE, CARD, PAN, EMPLOYEE];

fn sensitive_user_message() -> String {
    format!(
        "My phone is {PHONE}, card {CARD}, PAN {PAN}, employee {EMPLOYEE}. \
         Email {EMAIL} again, or {OTHER_EMAIL}."
    )
}

fn sensitive_body(stream: bool) -> Value {
    json!({
        "model": "gpt-4o-mini",
        "stream": stream,
        "messages": [
            { "role": "system", "content": format!("Be brief. Support contact: {EMAIL}") },
            { "role": "user", "content": sensitive_user_message() },
        ],
    })
}

/// A fake upstream that answers `echo: <last message>`, so any placeholder it
/// was sent comes straight back. Streamed replies are cut into 3-character
/// chunks, which splits every placeholder across chunks.
struct EchoUpstream;

impl wiremock::Respond for EchoUpstream {
    fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&request.body).expect("JSON request");
        let last = body["messages"]
            .as_array()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .expect("last message");
        let text = format!("echo: {last}");

        if body["stream"] != json!(true) {
            let reply = json!({
                "id": "chatcmpl-echo",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": "stop",
                }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 },
            });
            return json_response(&reply.to_string());
        }

        let event = |delta: Value, finish: Value| {
            let chunk = json!({
                "id": "chatcmpl-echo",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            });
            format!("data: {chunk}\n\n")
        };
        let chars: Vec<char> = text.chars().collect();
        let mut sse = event(json!({ "role": "assistant", "content": "" }), Value::Null);
        for piece in chars.chunks(3) {
            let content: String = piece.iter().collect();
            sse.push_str(&event(json!({ "content": content }), Value::Null));
        }
        sse.push_str(&event(json!({}), json!("stop")));
        sse.push_str("data: [DONE]\n\n");
        sse_response(&sse)
    }
}

async fn mock_echo_upstream(upstream: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(EchoUpstream)
        .mount(upstream)
        .await;
}

/// Everything the upstream received, as text.
async fn upstream_bodies(upstream: &MockServer) -> Vec<String> {
    upstream
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| String::from_utf8_lossy(&r.body).into_owned())
        .collect()
}

fn assert_no_secrets(text: &str, context: &str) {
    for secret in SECRETS {
        assert!(
            !text.contains(secret),
            "{context} leaked `{secret}`: {text}"
        );
    }
}

#[tokio::test]
async fn upstream_never_sees_original_values_and_client_gets_them_restored() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    let resp = gw.chat(Some(GATEWAY_KEY), sensitive_body(false)).await;
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();

    // The client sees the originals again.
    assert_eq!(
        body["choices"][0]["message"]["content"],
        format!("echo: {}", sensitive_user_message())
    );

    // The upstream saw only placeholders, numbered per request, with the same
    // value mapped to the same placeholder across messages.
    let sent = upstream_bodies(&upstream).await;
    assert_eq!(sent.len(), 1);
    assert_no_secrets(&sent[0], "upstream request");
    let request: Value = serde_json::from_str(&sent[0]).unwrap();
    assert_eq!(
        request["messages"][0]["content"],
        "Be brief. Support contact: <EMAIL_1>"
    );
    assert_eq!(
        request["messages"][1]["content"],
        "My phone is <PHONE_1>, card <CREDIT_CARD_1>, PAN <PAN_1>, \
         employee <EMPLOYEE_ID_1>. Email <EMAIL_1> again, or <EMAIL_2>."
    );
}

#[tokio::test]
async fn streamed_responses_are_restored_when_chunks_split_placeholders() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    let resp = gw.chat(Some(GATEWAY_KEY), sensitive_body(true)).await;
    assert_eq!(resp.status(), 200);
    let events = sse_data(&resp.text().await.unwrap());
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).expect("chunk is JSON"))
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, format!("echo: {}", sensitive_user_message()));
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );

    let sent = upstream_bodies(&upstream).await;
    assert_no_secrets(&sent[0], "upstream request");
}

#[tokio::test]
async fn text_without_sensitive_values_passes_through_unchanged() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    let mut body = chat_body(false);
    body["messages"][0]["content"] = json!("Use <b>bold</b>, order 12345, 2 < 3");
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "echo: Use <b>bold</b>, order 12345, 2 < 3"
    );
}

#[tokio::test]
async fn literal_placeholder_text_in_the_request_is_not_rewritten_in_the_reply() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    let mut body = chat_body(false);
    body["messages"][0]["content"] = json!(format!("Email <EMAIL_1> and {OTHER_EMAIL}"));
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;
    let reply: Value = resp.json().await.unwrap();

    // The real address got a fresh number; the user's literal stays as written.
    let sent = upstream_bodies(&upstream).await;
    let request: Value = serde_json::from_str(&sent[0]).unwrap();
    assert_eq!(
        request["messages"][0]["content"],
        "Email <EMAIL_1> and <EMAIL_2>"
    );
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        format!("echo: Email <EMAIL_1> and {OTHER_EMAIL}")
    );
}

#[tokio::test]
async fn a_card_number_next_to_other_digits_never_reaches_the_upstream() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    let text = "pay 4111111111111111 99, order 12 4111111111111111";
    let mut body = chat_body(false);
    body["messages"][0]["content"] = json!(text);
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;
    let reply: Value = resp.json().await.unwrap();

    let sent = upstream_bodies(&upstream).await;
    assert!(
        !sent[0].contains("4111"),
        "upstream saw the card: {}",
        sent[0]
    );
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        format!("echo: {text}")
    );
}

#[tokio::test]
async fn a_card_number_after_a_number_that_passes_luhn_never_reaches_the_upstream() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(&upstream, REDACTION_CONFIG, vec![]).await;

    // `1000000006 4111` passes Luhn, which used to swallow the card's head.
    let text = "ref 1000000006 4111 1111 1111 1111 and 2024-01-09 4111 1111 1111 1111";
    let mut body = chat_body(false);
    body["messages"][0]["content"] = json!(text);
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;
    let reply: Value = resp.json().await.unwrap();

    let sent = upstream_bodies(&upstream).await;
    assert!(
        !sent[0].contains("1111"),
        "upstream saw card digits: {}",
        sent[0]
    );
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        format!("echo: {text}")
    );
}

#[tokio::test]
async fn without_a_redaction_section_values_are_sent_as_is() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway(&upstream).await;

    gw.chat(Some(GATEWAY_KEY), sensitive_body(false)).await;
    let sent = upstream_bodies(&upstream).await;
    assert!(sent[0].contains(EMAIL), "control: redaction is opt-in");
}

#[tokio::test]
async fn cache_stores_masked_responses_and_restores_each_requests_own_values() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;
    let gw = start_gateway_with(
        &upstream,
        &format!("{REDACTION_CONFIG}{CACHE_CONFIG}"),
        vec![],
    )
    .await;

    // Same text apart from the address, so both mask to the same request.
    let ask = |email: &str| {
        let mut body = deterministic_body(false);
        body["messages"][0]["content"] = json!(format!("Write to {email}"));
        body
    };

    let first = gw.chat(Some(GATEWAY_KEY), ask(EMAIL)).await;
    assert_eq!(cache_header(&first).as_deref(), Some("miss"));
    let first: Value = first.json().await.unwrap();
    assert_eq!(
        first["choices"][0]["message"]["content"],
        format!("echo: Write to {EMAIL}")
    );

    let second = gw.chat(Some(GATEWAY_KEY), ask(OTHER_EMAIL)).await;
    assert_eq!(cache_header(&second).as_deref(), Some("hit"));
    let second: Value = second.json().await.unwrap();
    // Restored with the second request's own value, never the first one's.
    assert_eq!(
        second["choices"][0]["message"]["content"],
        format!("echo: Write to {OTHER_EMAIL}")
    );

    let sent = upstream_bodies(&upstream).await;
    assert_eq!(sent.len(), 1, "the second request was served from cache");
    assert_no_secrets(&sent[0], "upstream request");
}

#[tokio::test]
async fn invalid_redaction_config_stops_startup_with_a_clear_message() {
    for (extra, expected) in [
        ("[redaction]\npatterns = [\"ssn\"]\n", "ssn"),
        (
            "[redaction]\ncustom = [{ name = \"EMPLOYEE_ID\", regex = \"EMP-(\" }]\n",
            "EMPLOYEE_ID",
        ),
        (
            "[redaction]\ncustom = [{ name = \"lower\", regex = \"x\" }]\n",
            "lower",
        ),
    ] {
        let config = write_config("127.0.0.1:0", "http://127.0.0.1:1", "", extra);
        let output = gateway_command(&config)
            .output()
            .await
            .expect("run gateway binary");
        let _ = std::fs::remove_file(&config);

        assert!(!output.status.success(), "{extra}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("[redaction]"), "stderr was: {stderr}");
        assert!(stderr.contains(expected), "stderr was: {stderr}");
    }
}

#[tokio::test]
async fn an_oversized_cache_ttl_stops_startup_with_a_clear_message() {
    let config = write_config(
        "127.0.0.1:0",
        "http://127.0.0.1:1",
        "",
        "[cache]\nttl_secs = 99999999999999\n",
    );
    let output = gateway_command(&config)
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    // A panic would exit with 101 and print "panicked"; a config error exits 1.
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr was: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr was: {stderr}");
    assert!(stderr.contains("cache.ttl_secs"), "stderr was: {stderr}");
}

#[tokio::test]
async fn logs_never_contain_original_values() {
    let upstream = MockServer::start().await;
    mock_echo_upstream(&upstream).await;

    let listen = format!("127.0.0.1:{}", free_port());
    let config = write_config(&listen, &upstream.uri(), "", REDACTION_CONFIG);
    let mut child = gateway_command(&config)
        .env("RUST_LOG", "debug")
        // `tracing` logs to stdout; capture stderr too so nothing is missed.
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gateway binary");

    let http = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..100 {
        if http
            .get(format!("http://{listen}/health"))
            .send()
            .await
            .is_ok()
        {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(ready, "gateway did not become healthy");

    for stream in [false, true] {
        let resp = http
            .post(format!("http://{listen}/v1/chat/completions"))
            .bearer_auth(GATEWAY_KEY)
            .json(&sensitive_body(stream))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap();
    }

    child.kill().await.expect("stop gateway");
    let output = child.wait_with_output().await.expect("collect output");
    let _ = std::fs::remove_file(&config);

    let logs = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        logs.contains("masked sensitive values"),
        "expected the debug line: {logs}"
    );
    assert_no_secrets(&logs, "log output");
}

// ---- Phase 6: Anthropic + Ollama adapters and fallback routing -------------

const ANTHROPIC_MESSAGE: &str = include_str!("fixtures/anthropic_message.json");
const ANTHROPIC_STREAM: &str = include_str!("fixtures/anthropic_stream.sse");
const OLLAMA_CHAT: &str = include_str!("fixtures/ollama_chat.json");
const OLLAMA_STREAM: &str = include_str!("fixtures/ollama_stream.ndjson");
const OPENAI_ERROR_400: &str = include_str!("fixtures/openai_error_400.json");

/// `[server]` plus the `test-client` client.
fn gateway_header(listen: &str) -> String {
    format!(
        "[server]\nlisten = \"{listen}\"\n\n\
         [[clients]]\nid = \"test-client\"\napi_key_env = \"GW_TEST_KEY\"\n"
    )
}

fn openai_provider(name: &str, upstream: &MockServer, models: &str) -> String {
    format!(
        "\n[[providers]]\nname = \"{name}\"\nkind = \"openai\"\n\
         base_url = \"{}/v1\"\napi_key_env = \"GW_TEST_UPSTREAM_KEY\"\n\
         models = [{models}]\ntimeout_secs = 5\n",
        upstream.uri()
    )
}

fn anthropic_provider(name: &str, upstream: &MockServer, models: &str) -> String {
    format!(
        "\n[[providers]]\nname = \"{name}\"\nkind = \"anthropic\"\n\
         base_url = \"{}\"\napi_key_env = \"GW_TEST_ANTHROPIC_KEY\"\n\
         models = [{models}]\ntimeout_secs = 5\n",
        upstream.uri()
    )
}

/// Ollama needs no `api_key_env`.
fn ollama_provider(name: &str, upstream: &MockServer, models: &str) -> String {
    format!(
        "\n[[providers]]\nname = \"{name}\"\nkind = \"ollama\"\n\
         base_url = \"{}\"\nmodels = [{models}]\ntimeout_secs = 5\n",
        upstream.uri()
    )
}

/// Starts a gateway whose config is the header, the given provider blocks and
/// `tail` (routing, cache, usage, ...).
async fn start_with_providers(providers: &[String], tail: &str) -> TestGateway {
    let providers = providers.concat();
    let tail = tail.to_owned();
    start_gateway_text(
        move |listen| format!("{}{providers}{tail}", gateway_header(listen)),
        vec![],
    )
    .await
}

fn provider_header(resp: &reqwest::Response) -> Option<String> {
    resp.headers()
        .get("x-gateway-provider")
        .map(|v| v.to_str().unwrap().to_owned())
}

async fn mock_openai_status(server: &MockServer, status: u16, body: &str) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(status)
                .set_body_raw(body.as_bytes().to_vec(), "application/json"),
        )
        .mount(server)
        .await;
}

async fn received_json(server: &MockServer, index: usize) -> Value {
    let requests = server.received_requests().await.unwrap();
    serde_json::from_slice(&requests[index].body).expect("JSON request body")
}

fn sse_text(body: &str) -> String {
    sse_data(body)
        .iter()
        .filter(|e| e.as_str() != "[DONE]")
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter_map(|c| {
            c["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

const FALLBACK_RULES: &str =
    "\n[routing]\nrules = [{ model = \"gpt-*\", providers = [\"primary\", \"secondary\"] }]\n";

/// Two OpenAI-kind providers, `primary` then `secondary`, for any `gpt-*` model.
async fn fallback_gateway(primary: &MockServer, secondary: &MockServer, tail: &str) -> TestGateway {
    start_with_providers(
        &[
            openai_provider("primary", primary, "\"gpt-*\""),
            openai_provider("secondary", secondary, "\"gpt-*\""),
        ],
        &format!("{FALLBACK_RULES}{tail}"),
    )
    .await
}

#[tokio::test]
async fn primary_503_falls_back_and_the_request_succeeds() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello! How can I help?"
    );
    assert_eq!(upstream_calls(&primary).await, 1);
    assert_eq!(upstream_calls(&secondary).await, 1);
}

#[tokio::test]
async fn primary_400_is_passed_through_without_trying_the_fallback() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 400, OPENAI_ERROR_400).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(
        resp.status(),
        400,
        "the provider's refusal is passed through"
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("temperature"), "{message}");
    assert!(message.starts_with("primary:"), "{message}");
    assert_eq!(
        upstream_calls(&secondary).await,
        0,
        "no fallback after a 400"
    );
}

#[tokio::test]
async fn rate_limited_primary_also_falls_back() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 429, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
}

#[tokio::test]
async fn when_every_provider_fails_the_502_names_each_attempt() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 500, ERROR_503).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(resp.status(), 502);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "upstream_error");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("primary") && message.contains("secondary"),
        "{message}"
    );
}

#[tokio::test]
async fn a_rejection_after_a_transient_failure_is_not_blamed_on_the_client() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 400, OPENAI_ERROR_400).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(resp.status(), 502, "the real problem is the primary outage");
}

#[tokio::test]
async fn streams_fall_back_before_the_first_chunk_is_sent() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_upstream_chat(&secondary, sse_response(STREAM)).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    assert_eq!(sse_text(&resp.text().await.unwrap()), "Hello there");
}

#[tokio::test]
async fn a_stream_rejected_by_the_primary_is_passed_through() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 400, OPENAI_ERROR_400).await;
    mock_upstream_chat(&secondary, sse_response(STREAM)).await;
    let gw = fallback_gateway(&primary, &secondary, "").await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 400);
    assert_eq!(upstream_calls(&secondary).await, 0);
}

#[tokio::test]
async fn ollama_serves_as_a_translated_fallback_for_openai() {
    let primary = MockServer::start().await;
    let ollama = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(json_response(OLLAMA_CHAT))
        .mount(&ollama)
        .await;
    let gw = start_with_providers(
        &[
            openai_provider("primary", &primary, "\"gpt-*\""),
            ollama_provider("ollama", &ollama, "\"llama*\""),
        ],
        "\n[routing]\nrules = [{ model = \"gpt-*\", providers = [\"primary\", \"ollama\"] }]\n",
    )
    .await;

    let mut body = chat_body(false);
    body["max_tokens"] = json!(50);
    body["temperature"] = json!(0.2);
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("ollama"));
    let reply: Value = resp.json().await.unwrap();
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        "Hello from Ollama"
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["prompt_tokens"], 8);
    assert_eq!(reply["usage"]["completion_tokens"], 4);

    // The request was translated to Ollama's shape.
    let sent = received_json(&ollama, 0).await;
    assert_eq!(sent["model"], "gpt-4o-mini");
    assert_eq!(sent["stream"], false);
    assert_eq!(sent["options"]["num_predict"], 50);
    assert_eq!(sent["options"]["temperature"], 0.2);
    assert!(sent.get("max_tokens").is_none());
}

#[tokio::test]
async fn anthropic_requests_and_responses_are_translated() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(json_response(ANTHROPIC_MESSAGE))
        .mount(&upstream)
        .await;
    let gw = start_with_providers(
        &[anthropic_provider("anthropic", &upstream, "\"claude-*\"")],
        "",
    )
    .await;

    let resp = gw
        .chat(
            Some(GATEWAY_KEY),
            json!({
                "model": "claude-3-5-haiku",
                "messages": [
                    { "role": "system", "content": "Be brief." },
                    { "role": "user", "content": "Say hello" },
                ],
                "stop": "END",
            }),
        )
        .await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("anthropic"));
    let reply: Value = resp.json().await.unwrap();
    assert_eq!(reply["object"], "chat.completion");
    assert_eq!(reply["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        "Hello from Claude"
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["prompt_tokens"], 10);
    assert_eq!(reply["usage"]["completion_tokens"], 5);
    assert_eq!(reply["usage"]["total_tokens"], 15);

    // What Anthropic received: its own auth headers, system as a top-level
    // field, a mandatory max_tokens, and `stop` renamed.
    let request = &upstream.received_requests().await.unwrap()[0];
    assert_eq!(request.headers["x-api-key"], ANTHROPIC_KEY);
    assert_eq!(request.headers["anthropic-version"], "2023-06-01");
    assert!(
        request.headers.get("authorization").is_none(),
        "the gateway key must not be forwarded"
    );
    let sent = received_json(&upstream, 0).await;
    assert_eq!(sent["system"], "Be brief.");
    assert_eq!(
        sent["messages"],
        json!([{ "role": "user", "content": "Say hello" }])
    );
    assert_eq!(sent["max_tokens"], 4096);
    assert_eq!(sent["stop_sequences"], json!(["END"]));
    assert!(sent.get("stop").is_none());
}

/// `[usage]`/`[admin]`/`[pricing]` config text plus the files to clean up.
fn usage_config() -> (String, Vec<PathBuf>) {
    let db = std::env::temp_dir().join(format!("gw-e2e-{}.db", uuid::Uuid::new_v4()));
    let text = format!(
        "\n[usage]\nsqlite_path = \"{}\"\n\n[admin]\napi_key_env = \"GW_TEST_ADMIN_KEY\"\n\n\
         [pricing]\n\"anthropic/claude-*\" = {{ input = 1.0, output = 2.0 }}\n\
         \"secondary/gpt-*\" = {{ input = 1.0, output = 2.0 }}\n",
        db.display()
    );
    let scratch = ["", "-wal", "-shm"]
        .iter()
        .map(|suffix| PathBuf::from(format!("{}{suffix}", db.display())))
        .collect();
    (text, scratch)
}

async fn start_with_providers_and_usage(providers: &[String], tail: &str) -> TestGateway {
    let (usage, scratch) = usage_config();
    let providers = providers.concat();
    let tail = format!("{tail}{usage}");
    start_gateway_text(
        move |listen| format!("{}{providers}{tail}", gateway_header(listen)),
        scratch,
    )
    .await
}

#[tokio::test]
async fn anthropic_streams_are_translated_and_metered() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(sse_response(ANTHROPIC_STREAM))
        .mount(&upstream)
        .await;
    let gw = start_with_providers_and_usage(
        &[anthropic_provider("anthropic", &upstream, "\"claude-*\"")],
        "",
    )
    .await;

    let ask = |include_usage: bool| {
        let mut body = json!({
            "model": "claude-3-5-haiku",
            "stream": true,
            "messages": [{ "role": "user", "content": "Say hello" }],
        });
        if include_usage {
            body["stream_options"] = json!({ "include_usage": true });
        }
        body
    };

    // Client that did not ask for usage: it never sees a usage chunk.
    let plain = gw.chat(Some(GATEWAY_KEY), ask(false)).await;
    assert_eq!(provider_header(&plain).as_deref(), Some("anthropic"));
    let plain = plain.text().await.unwrap();
    assert_eq!(sse_text(&plain), "Hello from Claude");
    assert!(!plain.contains("\"usage\""), "{plain}");

    // Client that asked: the final chunk carries OpenAI-style usage.
    let asked = gw
        .chat(Some(GATEWAY_KEY), ask(true))
        .await
        .text()
        .await
        .unwrap();
    let events = sse_data(&asked);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks
        .iter()
        .any(|c| c["choices"][0]["finish_reason"] == "stop"));
    let last = chunks.last().unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 12);
    assert_eq!(last["usage"]["completion_tokens"], 6);

    // Anthropic would reject OpenAI-only options, so none were forwarded.
    let sent = received_json(&upstream, 1).await;
    assert_eq!(sent["stream"], true);
    assert!(sent.get("stream_options").is_none());

    // Both calls were metered from Anthropic's own counts.
    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["provider"], "anthropic");
    assert_eq!(rows[0]["requests"], 2);
    assert_eq!(rows[0]["prompt_tokens"], 24);
    assert_eq!(rows[0]["completion_tokens"], 12);
    let cost = rows[0]["cost_usd"].as_f64().unwrap();
    assert!((cost - 48e-6).abs() < 1e-12, "cost was {cost}"); // 2 * (12*1 + 6*2) / 1M
}

#[tokio::test]
async fn ollama_serves_requests_directly_streaming_and_not() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({ "stream": false })))
        .respond_with(json_response(OLLAMA_CHAT))
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(OLLAMA_STREAM.as_bytes().to_vec(), "application/x-ndjson"),
        )
        .mount(&upstream)
        .await;
    let gw = start_with_providers(&[ollama_provider("ollama", &upstream, "\"llama*\"")], "").await;

    let mut plain = chat_body(false);
    plain["model"] = json!("llama3.1");
    let resp = gw.chat(Some(GATEWAY_KEY), plain).await;
    assert_eq!(provider_header(&resp).as_deref(), Some("ollama"));
    let reply: Value = resp.json().await.unwrap();
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        "Hello from Ollama"
    );

    let mut streamed = chat_body(true);
    streamed["model"] = json!("llama3.1");
    streamed["stream_options"] = json!({ "include_usage": true });
    let resp = gw.chat(Some(GATEWAY_KEY), streamed).await;
    assert_eq!(resp.status(), 200);
    let body = resp.text().await.unwrap();
    assert_eq!(sse_text(&body), "Hello from Ollama");
    let events = sse_data(&body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let last: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 8);
    assert_eq!(last["usage"]["completion_tokens"], 4);

    // No key is configured for Ollama, so none is sent; and Ollama does not
    // get OpenAI-only fields.
    let requests = upstream.received_requests().await.unwrap();
    assert!(requests
        .iter()
        .all(|r| r.headers.get("authorization").is_none()));
    let sent = received_json(&upstream, 1).await;
    assert!(sent.get("stream_options").is_none());
}

/// Parses the data events of an SSE body into chunks (without `[DONE]`).
fn sse_chunks(body: &str) -> Vec<Value> {
    let events = sse_data(body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"), "{body}");
    events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect()
}

#[tokio::test]
async fn translated_streams_have_no_usage_chunk_unless_asked_even_without_metering() {
    let anthropic = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(sse_response(ANTHROPIC_STREAM))
        .mount(&anthropic)
        .await;
    let ollama = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(OLLAMA_STREAM.as_bytes().to_vec(), "application/x-ndjson"),
        )
        .mount(&ollama)
        .await;
    // No [usage] section: there is no meter to strip the usage chunk.
    let gw = start_with_providers(
        &[
            anthropic_provider("anthropic", &anthropic, "\"claude-*\""),
            ollama_provider("ollama", &ollama, "\"llama*\""),
        ],
        "",
    )
    .await;

    for model in ["claude-3-5-haiku", "llama3.1"] {
        let ask = |include_usage: bool| {
            let mut body = json!({
                "model": model,
                "stream": true,
                "messages": [{ "role": "user", "content": "Say hello" }],
            });
            if include_usage {
                body["stream_options"] = json!({ "include_usage": true });
            }
            body
        };

        let plain = gw
            .chat(Some(GATEWAY_KEY), ask(false))
            .await
            .text()
            .await
            .unwrap();
        for chunk in sse_chunks(&plain) {
            assert!(chunk.get("usage").is_none(), "{model}: {chunk}");
            // Naive clients index choices[0]; it must always exist.
            assert_eq!(
                chunk["choices"].as_array().unwrap().len(),
                1,
                "{model}: {chunk}"
            );
        }

        // A client that asked still gets the usage-only final chunk.
        let asked = gw
            .chat(Some(GATEWAY_KEY), ask(true))
            .await
            .text()
            .await
            .unwrap();
        let chunks = sse_chunks(&asked);
        let last = chunks.last().unwrap();
        assert_eq!(last["choices"], json!([]), "{model}");
        assert!(
            last["usage"]["prompt_tokens"].as_u64().unwrap() > 0,
            "{model}"
        );
    }
}

#[tokio::test]
async fn ollama_stream_chunks_share_one_completion_id() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(OLLAMA_STREAM.as_bytes().to_vec(), "application/x-ndjson"),
        )
        .mount(&upstream)
        .await;
    let gw = start_with_providers(&[ollama_provider("ollama", &upstream, "\"llama*\"")], "").await;

    let mut body = chat_body(true);
    body["model"] = json!("llama3.1");
    let text = gw.chat(Some(GATEWAY_KEY), body).await.text().await.unwrap();

    // The fixture's lines carry three different `created_at` values, but
    // OpenAI clients aggregate a completion by its single id.
    let ids: Vec<String> = sse_data(&text)
        .iter()
        .filter(|e| *e != "[DONE]")
        .map(|e| {
            let chunk: Value = serde_json::from_str(e).unwrap();
            chunk["id"].as_str().unwrap().to_owned()
        })
        .collect();
    assert!(ids.len() >= 3, "{ids:?}");
    assert!(ids.iter().all(|id| *id == ids[0]), "{ids:?}");
}

#[tokio::test]
async fn rules_apply_to_their_models_and_other_models_use_provider_lists() {
    let openai = MockServer::start().await;
    let anthropic = MockServer::start().await;
    mock_openai_status(&openai, 200, COMPLETION).await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(json_response(ANTHROPIC_MESSAGE))
        .mount(&anthropic)
        .await;
    let gw = start_with_providers(
        &[
            openai_provider("openai", &openai, "\"gpt-*\""),
            anthropic_provider("anthropic", &anthropic, "\"claude-*\""),
        ],
        // A rule for claude only; gpt models fall through to the provider list.
        "\n[routing]\nrules = [{ model = \"claude-*\", providers = [\"anthropic\"] }]\n",
    )
    .await;

    let gpt = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(provider_header(&gpt).as_deref(), Some("openai"));

    let mut claude = chat_body(false);
    claude["model"] = json!("claude-3-5-haiku");
    let claude = gw.chat(Some(GATEWAY_KEY), claude).await;
    assert_eq!(provider_header(&claude).as_deref(), Some("anthropic"));

    let mut unknown = chat_body(false);
    unknown["model"] = json!("mystery-1");
    assert_eq!(gw.chat(Some(GATEWAY_KEY), unknown).await.status(), 404);
}

#[tokio::test]
async fn usage_is_recorded_under_the_provider_that_actually_served_the_request() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let (usage, scratch) = usage_config();
    let gw = start_gateway_text(
        |listen| {
            format!(
                "{}{}{}{FALLBACK_RULES}{usage}",
                gateway_header(listen),
                openai_provider("primary", &primary, "\"gpt-*\""),
                openai_provider("secondary", &secondary, "\"gpt-*\""),
            )
        },
        scratch,
    )
    .await;

    gw.chat(Some(GATEWAY_KEY), chat_body(false))
        .await
        .text()
        .await
        .unwrap();

    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["provider"], "secondary");
    assert_eq!(rows[0]["prompt_tokens"], 9);
}

#[tokio::test]
async fn a_cache_hit_reports_the_provider_that_originally_answered() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, CACHE_CONFIG).await;

    let first = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(cache_header(&first).as_deref(), Some("miss"));
    assert_eq!(provider_header(&first).as_deref(), Some("secondary"));

    let second = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(cache_header(&second).as_deref(), Some("hit"));
    assert_eq!(provider_header(&second).as_deref(), Some("secondary"));
    assert_eq!(upstream_calls(&primary).await, 1);
    assert_eq!(upstream_calls(&secondary).await, 1);
}

#[tokio::test]
async fn invalid_provider_and_routing_config_stops_startup_with_a_clear_message() {
    let upstream = "http://127.0.0.1:1";
    let provider = |kind: &str, key: &str| {
        format!(
            "\n[[providers]]\nname = \"p\"\nkind = \"{kind}\"\nbase_url = \"{upstream}\"\n\
             {key}models = [\"x*\"]\n"
        )
    };
    for (providers, tail, expected) in [
        // A rule naming a provider that does not exist.
        (
            provider("ollama", ""),
            "\n[routing]\nrules = [{ model = \"x*\", providers = [\"nope\"] }]\n",
            "nope",
        ),
        // Anthropic and OpenAI need keys; only Ollama may go without.
        (provider("anthropic", ""), "", "api_key_env"),
        (provider("openai", ""), "", "api_key_env"),
        // A named key variable that is not set.
        (
            provider("anthropic", "api_key_env = \"GW_TEST_UNSET_VAR\"\n"),
            "",
            "GW_TEST_UNSET_VAR",
        ),
    ] {
        let config = write_config_text(&format!(
            "{}{providers}{tail}",
            gateway_header("127.0.0.1:0")
        ));
        let output = gateway_command(&config)
            .output()
            .await
            .expect("run gateway binary");
        let _ = std::fs::remove_file(&config);

        assert!(!output.status.success(), "{tail} {expected}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected),
            "expected `{expected}` in: {stderr}"
        );
    }
}

// ---- Phase 7: hardening ------------------------------------------------------

/// `[server]` plus the `test-client` client, with extra `[server]` settings.
fn gateway_header_with(listen: &str, server_extra: &str) -> String {
    format!(
        "[server]\nlisten = \"{listen}\"\n{server_extra}\n\n\
         [[clients]]\nid = \"test-client\"\napi_key_env = \"GW_TEST_KEY\"\n"
    )
}

/// A gateway process whose output is captured, for tests that inspect logs or
/// signal the process.
struct CapturedGateway {
    child: Child,
    base: String,
    config_path: PathBuf,
}

impl Drop for CapturedGateway {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.config_path);
    }
}

async fn spawn_captured(
    make_config: impl FnOnce(&str) -> String,
    rust_log: &str,
) -> CapturedGateway {
    spawn_captured_with_env(make_config, rust_log, &[]).await
}

/// Like [`spawn_captured`], with extra environment variables for the process.
async fn spawn_captured_with_env(
    make_config: impl FnOnce(&str) -> String,
    rust_log: &str,
    env: &[(&str, &str)],
) -> CapturedGateway {
    let listen = format!("127.0.0.1:{}", free_port());
    let config_path = write_config_text(&make_config(&listen));
    let mut command = gateway_command(&config_path);
    command.envs(env.iter().copied());
    let child = command
        .env("RUST_LOG", rust_log)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gateway binary");
    let gw = CapturedGateway {
        child,
        base: format!("http://{listen}"),
        config_path,
    };
    let http = reqwest::Client::new();
    for _ in 0..100 {
        if http.get(format!("{}/health", gw.base)).send().await.is_ok() {
            return gw;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("gateway did not become healthy within 10s");
}

impl CapturedGateway {
    fn sigterm(&self) {
        let pid = self.child.id().expect("gateway is running");
        let status = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("run kill");
        assert!(status.success());
    }

    /// Waits for the process to exit on its own and returns its status and
    /// everything it logged.
    async fn finish(self, within: Duration) -> (std::process::ExitStatus, String) {
        let mut this = self;
        let child = std::mem::replace(&mut this.child, dummy_child());
        let output = tokio::time::timeout(within, child.wait_with_output())
            .await
            .expect("gateway did not exit in time")
            .expect("collect output");
        let logs = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status, logs)
    }

    /// Stops the process now and returns what it logged.
    async fn kill(mut self) -> String {
        self.child.kill().await.expect("stop gateway");
        let child = std::mem::replace(&mut self.child, dummy_child());
        let output = child.wait_with_output().await.expect("collect output");
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    }
}

/// A placeholder so a `CapturedGateway` can give up its real child.
fn dummy_child() -> Child {
    Command::new("true").spawn().expect("spawn `true`")
}

fn json_lines(logs: &str) -> Vec<Value> {
    logs.lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}")))
        .collect()
}

fn find_log<'a>(lines: &'a [Value], message: &str) -> Option<&'a Value> {
    lines.iter().find(|l| l["message"] == message)
}

fn delayed(body: &str, secs: u64) -> ResponseTemplate {
    json_response(body).set_delay(Duration::from_secs(secs))
}

#[tokio::test]
async fn every_response_carries_a_request_id_and_good_client_ids_are_kept() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;
    let health = format!("{}/health", gw.base);

    let generated = gw.http.get(&health).send().await.unwrap();
    let generated = generated.headers()["x-request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    assert_eq!(generated.len(), 36, "a generated UUID: {generated}");

    let kept = gw
        .http
        .get(&health)
        .header("x-request-id", "trace-me_1.2")
        .send()
        .await
        .unwrap();
    assert_eq!(kept.headers()["x-request-id"], "trace-me_1.2");

    // An unsafe id is replaced, not echoed.
    let replaced = gw
        .http
        .get(&health)
        .header("x-request-id", "has space")
        .send()
        .await
        .unwrap();
    assert_ne!(replaced.headers()["x-request-id"], "has space");

    // Errors carry one too.
    let unauthorized = gw.chat(None, chat_body(false)).await;
    assert_eq!(unauthorized.status(), 401);
    assert!(unauthorized.headers().contains_key("x-request-id"));
}

#[tokio::test]
async fn logs_are_json_and_every_request_line_carries_the_request_id() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "info",
    )
    .await;
    let http = reqwest::Client::new();
    let chat = |model: &'static str, id: &'static str| {
        let http = http.clone();
        let url = format!("{}/v1/chat/completions", gw.base);
        async move {
            let mut body = chat_body(false);
            body["model"] = json!(model);
            http.post(url)
                .bearer_auth(GATEWAY_KEY)
                .header("x-request-id", id)
                .json(&body)
                .send()
                .await
                .unwrap()
        }
    };

    assert_eq!(chat("gpt-4o-mini", "ok-request-1").await.status(), 200);
    assert_eq!(
        chat("no-such-model", "rejected-request-2").await.status(),
        404
    );

    let logs = gw.kill().await;
    let lines = json_lines(&logs);

    // Access log for the successful request: status, latency, client, id.
    let done = lines
        .iter()
        .find(|l| l["message"] == "request completed" && l["span"]["request_id"] == "ok-request-1")
        .expect("access log line");
    assert_eq!(done["status"], 200);
    assert_eq!(done["path"], "/v1/chat/completions");
    assert_eq!(done["method"], "POST");
    assert!(done["latency_ms"].is_u64(), "{done}");
    assert_eq!(done["span"]["client"], "test-client");

    // A warning raised deep in the pipeline carries the same id through the span.
    let rejected = lines
        .iter()
        .find(|l| {
            l["message"] == "request rejected" && l["span"]["request_id"] == "rejected-request-2"
        })
        .expect("pipeline warning for the rejected request");
    assert_eq!(rejected["level"], "WARN");
    assert_eq!(rejected["span"]["client"], "test-client");

    // Health checks stay out of the info log.
    assert!(lines.iter().all(|l| l["path"] != "/health"));
    assert!(find_log(&lines, "gateway started").is_some());
}

#[tokio::test]
async fn text_log_format_is_available_for_development() {
    let upstream = MockServer::start().await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}",
                gateway_header_with(listen, "log_format = \"text\""),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "info",
    )
    .await;
    reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.base))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();

    let logs = gw.kill().await;
    assert!(logs.contains("request completed"), "{logs}");
    assert!(
        logs.lines().all(|l| !l.trim_start().starts_with('{')),
        "text format must not emit JSON: {logs}"
    );
}

const SMALL_BODY_LIMIT: &str = "max_body_bytes = 1024";

async fn limited_body_gateway(upstream: &MockServer) -> TestGateway {
    start_gateway_text(
        |listen| {
            format!(
                "{}{}",
                gateway_header_with(listen, SMALL_BODY_LIMIT),
                openai_provider("openai", upstream, "\"gpt-*\"")
            )
        },
        vec![],
    )
    .await
}

fn big_body() -> Value {
    let mut body = chat_body(false);
    body["messages"][0]["content"] = json!("x".repeat(2048));
    body
}

#[tokio::test]
async fn oversized_bodies_get_413_in_the_openai_error_shape() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = limited_body_gateway(&upstream).await;

    // Declared Content-Length over the limit: refused up front.
    let declared = gw.chat(Some(GATEWAY_KEY), big_body()).await;
    assert_eq!(declared.status(), 413);
    let body: Value = declared.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"].as_str().unwrap().contains("1024"));

    // Chunked upload (no Content-Length): cut off while reading.
    let payload = serde_json::to_vec(&big_body()).unwrap();
    let pieces: Vec<Result<Vec<u8>, std::io::Error>> =
        payload.chunks(256).map(|c| Ok(c.to_vec())).collect();
    let chunked = gw
        .http
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(GATEWAY_KEY)
        .header("content-type", "application/json")
        .body(reqwest::Body::wrap_stream(futures::stream::iter(pieces)))
        .send()
        .await
        .unwrap();
    assert_eq!(chunked.status(), 413);

    assert_eq!(
        upstream_calls(&upstream).await,
        0,
        "nothing oversized reaches a provider"
    );
}

#[tokio::test]
async fn bodies_within_the_limit_still_work_and_auth_comes_before_the_size_check() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = limited_body_gateway(&upstream).await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        200
    );
    // An unauthenticated caller learns nothing about limits and costs nothing to read.
    assert_eq!(gw.chat(Some("wrong-key"), big_body()).await.status(), 401);
    assert_eq!(gw.chat(None, big_body()).await.status(), 401);
}

#[tokio::test]
async fn requests_that_take_too_long_get_504() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, delayed(COMPLETION, 3)).await;
    let gw = start_gateway_text(
        |listen| {
            format!(
                "{}{}",
                gateway_header_with(listen, "request_timeout_secs = 1"),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        vec![],
    )
    .await;

    let started = std::time::Instant::now();
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    let elapsed = started.elapsed();

    assert_eq!(resp.status(), 504);
    assert!(resp.headers().contains_key("x-request-id"));
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "timeout_error");
    assert!(
        elapsed < Duration::from_millis(2500),
        "cut off by the 1s limit, not the 3s upstream: {elapsed:?}"
    );
    // The gateway is still healthy afterwards.
    let health = gw
        .http
        .get(format!("{}/health", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), 200);
}

/// An upstream that starts an SSE response, sends one chunk, then goes silent.
async fn stalling_stream_upstream() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let mut request = vec![0u8; 8192];
                let _ = socket.read(&mut request).await;
                let event = format!(
                    "data: {}\n\n",
                    json!({
                        "id": "c", "object": "chat.completion.chunk", "created": 1,
                        "model": "gpt-4o-mini",
                        "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "Hi" },
                                      "finish_reason": null }],
                    })
                );
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                            transfer-encoding: chunked\r\n\r\n";
                let chunk = format!("{:x}\r\n{event}\r\n", event.len());
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(chunk.as_bytes()).await;
                // ...and then nothing, until the test is over.
                tokio::time::sleep(Duration::from_secs(60)).await;
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn a_stalled_stream_is_cut_off_with_an_error_event() {
    let upstream = stalling_stream_upstream().await;
    let gw = start_gateway_text(
        |listen| {
            format!(
                "{}\n[[providers]]\nname = \"openai\"\nkind = \"openai\"\n\
                 base_url = \"{upstream}/v1\"\napi_key_env = \"GW_TEST_UPSTREAM_KEY\"\n\
                 models = [\"gpt-*\"]\ntimeout_secs = 30\n",
                gateway_header_with(listen, "stream_idle_timeout_secs = 1")
            )
        },
        vec![],
    )
    .await;

    let started = std::time::Instant::now();
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 200);
    let body = resp.text().await.unwrap();
    let elapsed = started.elapsed();

    let events = sse_data(&body);
    let first: Value = serde_json::from_str(&events[0]).unwrap();
    assert_eq!(first["choices"][0]["delta"]["content"], "Hi");
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "timeout_error");
    assert!(!events.iter().any(|e| e == "[DONE]"), "{events:?}");
    assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
}

#[tokio::test]
async fn sigterm_lets_in_flight_requests_finish_then_exits_cleanly() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, delayed(COMPLETION, 2)).await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "info",
    )
    .await;

    // A request that is still waiting on the (slow) upstream when SIGTERM lands.
    let url = format!("{}/v1/chat/completions", gw.base);
    let in_flight = tokio::spawn(async move {
        reqwest::Client::new()
            .post(url)
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(false))
            .send()
            .await
            .map(|r| r.status())
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    gw.sigterm();
    tokio::time::sleep(Duration::from_millis(300)).await;

    // The listener is closed: new connections are refused while it drains.
    let fresh = reqwest::Client::new()
        .get(format!("{}/health", gw.base))
        .send()
        .await;
    assert!(
        fresh.is_err(),
        "new connections must be refused during shutdown"
    );

    // The request that was already running completes normally.
    let status = in_flight
        .await
        .unwrap()
        .expect("in-flight request must finish");
    assert_eq!(status, 200);

    let (exit, logs) = gw.finish(Duration::from_secs(8)).await;
    assert!(exit.success(), "{exit:?}");
    let lines = json_lines(&logs);
    assert!(find_log(
        &lines,
        "shutdown signal received; draining in-flight requests"
    )
    .is_some());
    assert!(find_log(&lines, "shutdown complete").is_some());
}

#[tokio::test]
async fn shutdown_does_not_wait_forever_for_stuck_requests() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, delayed(COMPLETION, 4)).await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}",
                gateway_header_with(listen, "shutdown_timeout_secs = 1"),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "info",
    )
    .await;

    let url = format!("{}/v1/chat/completions", gw.base);
    let stuck = tokio::spawn(async move {
        reqwest::Client::new()
            .post(url)
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(false))
            .send()
            .await
            .map(|r| r.status())
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let signalled = std::time::Instant::now();
    gw.sigterm();

    // Exits after the 1s grace period, well before the upstream's 4s answer.
    let (exit, logs) = gw.finish(Duration::from_secs(3)).await;
    assert!(exit.success(), "{exit:?}");
    assert!(signalled.elapsed() < Duration::from_millis(3500));
    assert!(logs.contains("grace period elapsed"), "{logs}");

    // The stuck request was dropped, not answered.
    let outcome = stuck.await.unwrap();
    let answered_ok = matches!(&outcome, Ok(status) if *status == 200);
    assert!(!answered_ok, "{outcome:?}");
}

// ---- Compatibility: request shapes ----------------------------------------------

#[tokio::test]
async fn tool_calling_requests_get_a_clear_400_and_never_reach_a_provider() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    let mut body = chat_body(false);
    body["tools"] = json!([{ "type": "function", "function": { "name": "get_weather" } }]);
    body["tool_choice"] = json!("auto");
    let resp = gw.chat(Some(GATEWAY_KEY), body).await;

    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("`tools`") && message.contains("`tool_choice`"),
        "{message}"
    );
    assert_eq!(upstream_calls(&upstream).await, 0);

    // Switching tool use explicitly off is harmless and still works.
    let mut off = chat_body(false);
    off["tool_choice"] = json!("none");
    off["tools"] = json!([]);
    assert_eq!(gw.chat(Some(GATEWAY_KEY), off).await.status(), 200);
}

#[tokio::test]
async fn developer_role_and_text_part_content_are_accepted() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    let resp = gw
        .chat(
            Some(GATEWAY_KEY),
            json!({
                "model": "gpt-4o-mini",
                "messages": [
                    { "role": "developer", "content": "Be brief." },
                    { "role": "user", "content": [
                        { "type": "text", "text": "Hello" },
                        { "type": "text", "text": "world" },
                    ]},
                ],
            }),
        )
        .await;
    assert_eq!(resp.status(), 200);

    // The provider receives the canonical shape: `system` and plain strings.
    let sent = received_json(&upstream, 0).await;
    assert_eq!(
        sent["messages"],
        json!([
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Hello\nworld" },
        ])
    );
}

#[tokio::test]
async fn images_and_other_non_text_parts_are_refused_clearly() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    let resp = gw
        .chat(
            Some(GATEWAY_KEY),
            json!({
                "model": "gpt-4o-mini",
                "messages": [{ "role": "user", "content": [
                    { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } },
                ]}],
            }),
        )
        .await;

    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("image_url") && message.contains("only text"),
        "{message}"
    );
    assert_eq!(upstream_calls(&upstream).await, 0);
}

// ---- Compatibility: per-client model allowlists -----------------------------------

/// `test-client` may use only `gpt-4o-mini` and `claude-*`; `other` is unrestricted.
async fn allowlist_gateway(upstream: &MockServer) -> TestGateway {
    start_gateway_full(
        upstream,
        "allowed_models = [\"gpt-4o-mini\", \"claude-*\"]",
        "[[clients]]\nid = \"other\"\napi_key_env = \"GW_TEST_KEY_OTHER\"\n",
        vec![],
    )
    .await
}

fn chat_body_for(model: &str) -> Value {
    let mut body = chat_body(false);
    body["model"] = json!(model);
    body
}

#[tokio::test]
async fn clients_may_only_use_models_on_their_allowlist() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = allowlist_gateway(&upstream).await;

    let allowed = gw
        .chat(Some(GATEWAY_KEY), chat_body_for("gpt-4o-mini"))
        .await;
    assert_eq!(allowed.status(), 200);

    let denied = gw.chat(Some(GATEWAY_KEY), chat_body_for("gpt-4o")).await;
    assert_eq!(denied.status(), 403);
    let body: Value = denied.json().await.unwrap();
    assert_eq!(body["error"]["type"], "permission_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("`gpt-4o`"));

    // Only the allowed request reached the provider.
    assert_eq!(upstream_calls(&upstream).await, 1);
}

#[tokio::test]
async fn clients_without_an_allowlist_are_unrestricted() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = allowlist_gateway(&upstream).await;

    assert_eq!(
        gw.chat(Some(OTHER_KEY), chat_body_for("gpt-4o"))
            .await
            .status(),
        200
    );
}

#[tokio::test]
async fn the_allowlist_is_checked_before_routing_and_streaming() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = allowlist_gateway(&upstream).await;

    // An unknown model is a 404 for an unrestricted client but a 403 for a
    // restricted one: the restriction is applied first and says why.
    assert_eq!(
        gw.chat(Some(OTHER_KEY), chat_body_for("mystery-1"))
            .await
            .status(),
        404
    );
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body_for("mystery-1"))
            .await
            .status(),
        403
    );

    let mut streamed = chat_body_for("gpt-4o");
    streamed["stream"] = json!(true);
    assert_eq!(gw.chat(Some(GATEWAY_KEY), streamed).await.status(), 403);
}

#[tokio::test]
async fn an_empty_allowlist_stops_startup_with_a_clear_message() {
    for bad in ["allowed_models = []", "allowed_models = [\"\"]"] {
        let config = write_config("127.0.0.1:0", "http://127.0.0.1:1", bad, "");
        let output = gateway_command(&config)
            .output()
            .await
            .expect("run gateway binary");
        let _ = std::fs::remove_file(&config);

        assert!(!output.status.success(), "{bad}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("allowed_models"), "stderr was: {stderr}");
    }
}

// ---- Compatibility: aliases and per-provider model names ------------------------

const ALIAS_RULES: &str = "\n[routing]\nrules = [{ model = \"fast\", providers = \
    [{ provider = \"secondary\", model = \"gpt-4o-mini\" }] }]\n";

#[tokio::test]
async fn an_alias_is_sent_upstream_under_its_real_model_name() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_with_providers(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        ALIAS_RULES,
    )
    .await;

    // "fast" matches no provider's `models` list; only the rule makes it work.
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body_for("fast")).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    assert_eq!(received_json(&upstream, 0).await["model"], "gpt-4o-mini");
}

#[tokio::test]
async fn usage_and_cache_hits_are_recorded_under_the_real_model_name() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_with_providers_and_usage(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        &format!("{ALIAS_RULES}{CACHE_CONFIG}"),
    )
    .await;

    // One provider call and one cache hit, both asked for as "fast".
    for _ in 0..2 {
        let mut body = chat_body_for("fast");
        body["temperature"] = json!(0);
        assert_eq!(gw.chat(Some(GATEWAY_KEY), body).await.status(), 200);
    }
    assert_eq!(upstream_calls(&upstream).await, 1);

    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "hit and miss share one row group: {rows:?}");
    // The alias never appears; the priced model does ("secondary/gpt-*").
    assert_eq!(rows[0]["model"], "gpt-4o-mini");
    assert_eq!(rows[0]["requests"], 2);
    assert_eq!(rows[0]["cache_hits"], 1);
    let cost = rows[0]["cost_usd"].as_f64().unwrap();
    assert!(
        (cost - 23e-6).abs() < 1e-12,
        "priced as gpt-4o-mini, got {cost}"
    );
}

#[tokio::test]
async fn a_fallback_provider_is_asked_for_a_model_it_actually_serves() {
    let primary = MockServer::start().await;
    let ollama = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(json_response(OLLAMA_CHAT))
        .mount(&ollama)
        .await;
    let gw = start_with_providers(
        &[
            openai_provider("primary", &primary, "\"gpt-*\""),
            ollama_provider("ollama", &ollama, "\"llama*\""),
        ],
        "\n[routing]\nrules = [{ model = \"gpt-*\", providers = \
         [\"primary\", { provider = \"ollama\", model = \"llama3.1\" }] }]\n",
    )
    .await;

    let resp = gw
        .chat(Some(GATEWAY_KEY), chat_body_for("gpt-4o-mini"))
        .await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("ollama"));
    // The primary saw the client's name; Ollama saw its own.
    assert_eq!(received_json(&primary, 0).await["model"], "gpt-4o-mini");
    assert_eq!(received_json(&ollama, 0).await["model"], "llama3.1");
}

#[tokio::test]
async fn a_cheaper_model_on_the_same_provider_can_be_the_fallback() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "model": "gpt-4o" })))
        .respond_with(
            ResponseTemplate::new(503)
                .set_body_raw(ERROR_503.as_bytes().to_vec(), "application/json"),
        )
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "model": "gpt-4o-mini" })))
        .respond_with(json_response(COMPLETION))
        .mount(&upstream)
        .await;
    let gw = start_with_providers(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        "\n[routing]\nrules = [{ model = \"smart\", providers = [\
         { provider = \"secondary\", model = \"gpt-4o\" }, \
         { provider = \"secondary\", model = \"gpt-4o-mini\" }] }]\n",
    )
    .await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body_for("smart")).await;

    assert_eq!(resp.status(), 200);
    let tried: Vec<Value> = {
        let mut seen = Vec::new();
        for i in 0..upstream_calls(&upstream).await {
            seen.push(received_json(&upstream, i).await["model"].clone());
        }
        seen
    };
    assert_eq!(tried, [json!("gpt-4o"), json!("gpt-4o-mini")]);
}

#[tokio::test]
async fn aliases_work_with_allowlists_without_exposing_the_real_model() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    // The base provider is named "openai" in this harness.
    let gw = start_gateway_full(
        &upstream,
        "allowed_models = [\"fast\"]",
        "\n[routing]\nrules = [{ model = \"fast\", providers = \
         [{ provider = \"openai\", model = \"gpt-4o-mini\" }] }]\n",
        vec![],
    )
    .await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body_for("fast"))
            .await
            .status(),
        200
    );
    // The client is allowed the alias, not the model behind it.
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body_for("gpt-4o-mini"))
            .await
            .status(),
        403
    );
}

#[tokio::test]
async fn a_routing_target_naming_an_unknown_provider_stops_startup() {
    let config = write_config(
        "127.0.0.1:0",
        "http://127.0.0.1:1",
        "",
        "\n[routing]\nrules = [{ model = \"fast\", providers = \
         [{ provider = \"nope\", model = \"m\" }] }]\n",
    );
    let output = gateway_command(&config)
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unknown provider `nope`"),
        "stderr was: {stderr}"
    );
}

// ---- Compatibility: GET /v1/models --------------------------------------------------

/// Two providers listing some exact names and some globs, plus one alias.
fn model_providers(openai: &MockServer, ollama: &MockServer) -> [String; 2] {
    [
        openai_provider("openai", openai, "\"gpt-4o-mini\", \"gpt-*\""),
        ollama_provider("ollama", ollama, "\"llama3.1\", \"qwen*\""),
    ]
}

const FAST_ALIAS: &str = "\n[routing]\nrules = [{ model = \"fast\", providers = \
    [{ provider = \"openai\", model = \"gpt-4o-mini\" }] }]\n";

async fn get_models(gw: &TestGateway, key: Option<&str>) -> reqwest::Response {
    let mut req = gw.http.get(format!("{}/v1/models", gw.base));
    if let Some(key) = key {
        req = req.bearer_auth(key);
    }
    req.send().await.expect("gateway reachable")
}

fn listed(body: &Value) -> Vec<(String, String)> {
    body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|m| {
            (
                m["id"].as_str().unwrap().to_owned(),
                m["owned_by"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[tokio::test]
async fn models_lists_exact_names_and_aliases_but_not_globs() {
    let (openai, ollama) = (MockServer::start().await, MockServer::start().await);
    let gw = start_with_providers(&model_providers(&openai, &ollama), FAST_ALIAS).await;

    let resp = get_models(&gw, Some(GATEWAY_KEY)).await;

    assert_eq!(resp.status(), 200);
    assert!(resp.headers().contains_key("x-request-id"));
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["object"], "model");
    // Sorted by id; `gpt-*` and `qwen*` cannot be enumerated and are left out.
    assert_eq!(
        listed(&body),
        [
            ("fast".to_owned(), "gateway".to_owned()),
            ("gpt-4o-mini".to_owned(), "openai".to_owned()),
            ("llama3.1".to_owned(), "ollama".to_owned()),
        ]
    );
}

#[tokio::test]
async fn models_requires_a_valid_gateway_key() {
    let (openai, ollama) = (MockServer::start().await, MockServer::start().await);
    let gw = start_with_providers(&model_providers(&openai, &ollama), FAST_ALIAS).await;

    for key in [None, Some("wrong-key")] {
        let resp = get_models(&gw, key).await;
        assert_eq!(resp.status(), 401, "key = {key:?}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");
    }
}

#[tokio::test]
async fn models_shows_each_client_only_what_it_may_use() {
    let (openai, ollama) = (MockServer::start().await, MockServer::start().await);
    let providers = model_providers(&openai, &ollama).concat();
    let gw = start_gateway_text(
        |listen| {
            // `test-client` may use only the alias; `other` is unrestricted.
            let header = gateway_header(listen).replace(
                "api_key_env = \"GW_TEST_KEY\"\n",
                "api_key_env = \"GW_TEST_KEY\"\nallowed_models = [\"fast\"]\n",
            );
            format!(
                "{header}{providers}{FAST_ALIAS}\n[[clients]]\nid = \"other\"\n\
                 api_key_env = \"GW_TEST_KEY_OTHER\"\n"
            )
        },
        vec![],
    )
    .await;

    let restricted: Value = get_models(&gw, Some(GATEWAY_KEY))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(
        listed(&restricted),
        [("fast".to_owned(), "gateway".to_owned())]
    );

    let unrestricted: Value = get_models(&gw, Some(OTHER_KEY)).await.json().await.unwrap();
    assert_eq!(unrestricted["data"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn models_is_an_empty_list_when_every_name_is_a_glob() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await; // the harness provider only has `gpt-*`

    let resp = get_models(&gw, Some(GATEWAY_KEY)).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.json::<Value>().await.unwrap(),
        json!({ "object": "list", "data": [] })
    );
}

// ---- Reliability: retry and circuit breaker ------------------------------------------

/// `[resilience]` with fast, deterministic settings for tests.
fn resilience(extra: &str) -> String {
    format!("\n[resilience]\nretry_backoff_ms = 10\n{extra}\n")
}

fn status_response(status: u16, body: &str) -> ResponseTemplate {
    ResponseTemplate::new(status).set_body_raw(body.as_bytes().to_vec(), "application/json")
}

/// Answers the first `times` requests with `first`, then every later one with `then`.
async fn mock_sequence(
    server: &MockServer,
    first: ResponseTemplate,
    times: u64,
    then: ResponseTemplate,
) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(first)
        .up_to_n_times(times)
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(then)
        .mount(server)
        .await;
}

async fn single_provider_gateway(upstream: &MockServer, tail: &str) -> TestGateway {
    start_with_providers(&[openai_provider("openai", upstream, "\"gpt-*\"")], tail).await
}

#[tokio::test]
async fn a_lone_provider_is_retried_after_a_transient_failure() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(503, ERROR_503),
        1,
        status_response(200, COMPLETION),
    )
    .await;
    let gw = single_provider_gateway(&upstream, &resilience("retries = 1")).await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(upstream_calls(&upstream).await, 2);
}

#[tokio::test]
async fn without_a_resilience_section_nothing_is_retried() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(503, ERROR_503),
        1,
        status_response(200, COMPLETION),
    )
    .await;
    let gw = single_provider_gateway(&upstream, "").await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        502
    );
    assert_eq!(upstream_calls(&upstream).await, 1);
}

#[tokio::test]
async fn the_upstream_retry_after_is_honoured() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(429, ERROR_503).insert_header("retry-after", "1"),
        1,
        status_response(200, COMPLETION),
    )
    .await;
    let gw = single_provider_gateway(&upstream, &resilience("retries = 1")).await;

    let started = std::time::Instant::now();
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    let elapsed = started.elapsed();

    assert_eq!(resp.status(), 200);
    assert_eq!(upstream_calls(&upstream).await, 2);
    // It waited as long as the provider asked (the 10 ms backoff alone would not).
    assert!(
        elapsed >= Duration::from_millis(950),
        "waited only {elapsed:?}"
    );
}

#[tokio::test]
async fn a_retry_after_beyond_the_cap_is_not_waited_for() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(
        &upstream,
        status_response(429, ERROR_503).insert_header("retry-after", "30"),
    )
    .await;
    let gw = single_provider_gateway(
        &upstream,
        &resilience("retries = 3\nmax_retry_wait_secs = 2"),
    )
    .await;

    let started = std::time::Instant::now();
    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(resp.status(), 502);
    assert_eq!(upstream_calls(&upstream).await, 1, "not retried");
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "gave up at once"
    );
}

#[tokio::test]
async fn retries_stop_at_the_configured_limit() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, status_response(503, ERROR_503)).await;
    let gw = single_provider_gateway(&upstream, &resilience("retries = 2")).await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        502
    );
    assert_eq!(
        upstream_calls(&upstream).await,
        3,
        "one try plus two retries"
    );
}

#[tokio::test]
async fn falling_back_comes_before_retrying() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, &resilience("retries = 3")).await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    assert_eq!(
        upstream_calls(&primary).await,
        1,
        "no retry while a fallback exists"
    );
    assert_eq!(upstream_calls(&secondary).await, 1);
}

#[tokio::test]
async fn rejections_are_never_retried() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, status_response(400, OPENAI_ERROR_400)).await;
    let gw = single_provider_gateway(&upstream, &resilience("retries = 3")).await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        400
    );
    assert_eq!(upstream_calls(&upstream).await, 1);
}

#[tokio::test]
async fn streams_are_retried_until_they_can_start() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(503, ERROR_503),
        1,
        sse_response(STREAM),
    )
    .await;
    let gw = single_provider_gateway(&upstream, &resilience("retries = 1")).await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;

    assert_eq!(resp.status(), 200);
    assert_eq!(sse_text(&resp.text().await.unwrap()), "Hello there");
    assert_eq!(upstream_calls(&upstream).await, 2);
}

/// A breaker that opens after two failures and probes again after one second.
const QUICK_BREAKER: &str = "retries = 0\nbreaker_failure_threshold = 2\nbreaker_cooldown_secs = 1";

#[tokio::test]
async fn a_failing_primary_is_skipped_until_its_cooldown_ends() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, &resilience(QUICK_BREAKER)).await;

    // Two failures open the circuit; every request is still answered by the fallback.
    for _ in 0..2 {
        assert_eq!(
            gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
            200
        );
    }
    assert_eq!(upstream_calls(&primary).await, 2);

    // Open: the primary is not contacted at all.
    for _ in 0..3 {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    }
    assert_eq!(upstream_calls(&primary).await, 2, "skipped while open");

    // After the cooldown one trial request goes to the primary; it fails again,
    // so the circuit reopens and the primary is left alone once more.
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        200
    );
    assert_eq!(upstream_calls(&primary).await, 3, "exactly one trial");
    gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    assert_eq!(upstream_calls(&primary).await, 3, "reopened");
}

#[tokio::test]
async fn a_recovered_primary_takes_traffic_again() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_sequence(
        &primary,
        status_response(503, ERROR_503),
        2,
        status_response(200, COMPLETION),
    )
    .await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, &resilience(QUICK_BREAKER)).await;

    for _ in 0..3 {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(provider_header(&resp).as_deref(), Some("secondary"));
    }
    tokio::time::sleep(Duration::from_millis(1200)).await;

    // The trial succeeds, the circuit closes, and the primary is preferred again.
    for _ in 0..2 {
        let resp = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        assert_eq!(provider_header(&resp).as_deref(), Some("primary"));
    }
}

#[tokio::test]
async fn the_only_provider_is_never_blocked_by_its_own_circuit() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, status_response(503, ERROR_503)).await;
    let gw = single_provider_gateway(
        &upstream,
        &resilience("retries = 0\nbreaker_failure_threshold = 1\nbreaker_cooldown_secs = 60"),
    )
    .await;

    for _ in 0..4 {
        assert_eq!(
            gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
            502
        );
    }
    // Fail open: nothing else to use, so every request still reaches it.
    assert_eq!(upstream_calls(&upstream).await, 4);
}

#[tokio::test]
async fn client_errors_do_not_trip_the_breaker() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 400, OPENAI_ERROR_400).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(
        &primary,
        &secondary,
        &resilience("retries = 0\nbreaker_failure_threshold = 1\nbreaker_cooldown_secs = 60"),
    )
    .await;

    // A 400 means the primary is up and just disliked the request. If it counted
    // as a failure, request 2 would skip the primary and succeed on the fallback.
    for _ in 0..3 {
        assert_eq!(
            gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
            400
        );
    }
    assert_eq!(upstream_calls(&primary).await, 3);
    assert_eq!(upstream_calls(&secondary).await, 0);
}

#[tokio::test]
async fn invalid_resilience_settings_stop_startup() {
    let config = write_config(
        "127.0.0.1:0",
        "http://127.0.0.1:1",
        "",
        "\n[resilience]\nretries = 50\n",
    );
    let output = gateway_command(&config)
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("resilience.retries"),
        "stderr was: {stderr}"
    );
}

// ---- Reliability: single-flight caching ---------------------------------------------

#[tokio::test]
async fn a_burst_of_identical_requests_costs_one_provider_call() {
    let upstream = MockServer::start().await;
    // Slow enough that all eight requests are in flight at once.
    mock_upstream_chat(
        &upstream,
        json_response(COMPLETION).set_delay(Duration::from_millis(600)),
    )
    .await;
    let gw = cached_gateway(&upstream).await;

    let responses = futures::future::join_all(
        (0..8).map(|_| gw.chat(Some(GATEWAY_KEY), deterministic_body(false))),
    )
    .await;

    assert_eq!(
        upstream_calls(&upstream).await,
        1,
        "one fetch for eight requests"
    );
    let mut hits = 0;
    for resp in responses {
        assert_eq!(resp.status(), 200);
        if cache_header(&resp).as_deref() == Some("hit") {
            hits += 1;
        }
        let body: Value = resp.json().await.unwrap();
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "Hello! How can I help?"
        );
    }
    assert_eq!(
        hits, 7,
        "everyone but the leader was served from its result"
    );
}

#[tokio::test]
async fn coalesced_requests_are_metered_as_cache_hits_with_their_own_pii_restored() {
    let upstream = MockServer::start().await;
    mock_metered_upstream(&upstream).await;
    let gw = start_metered_gateway_with(&upstream, CACHE_CONFIG).await;

    let responses = futures::future::join_all(
        (0..4).map(|_| gw.chat(Some(GATEWAY_KEY), deterministic_body(false))),
    )
    .await;
    for resp in responses {
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap();
    }

    let rows = totals(&gw, "").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["requests"], 4);
    // Whether a request waited or arrived later, only one went to the provider.
    assert_eq!(rows[0]["cache_hits"], 3);
    assert_eq!(upstream_calls(&upstream).await, 1);
}

#[tokio::test]
async fn failed_fetches_are_not_cached_and_do_not_strand_waiting_requests() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(503, ERROR_503).set_delay(Duration::from_millis(300)),
        1,
        json_response(COMPLETION),
    )
    .await;
    let gw = cached_gateway(&upstream).await;

    let responses = futures::future::join_all(
        (0..3).map(|_| gw.chat(Some(GATEWAY_KEY), deterministic_body(false))),
    )
    .await;

    let statuses: Vec<u16> = responses.iter().map(|r| r.status().as_u16()).collect();
    // The leader's 503 is its own; the two released waiters fetched and succeeded.
    assert_eq!(
        statuses.iter().filter(|s| **s == 502).count(),
        1,
        "{statuses:?}"
    );
    assert_eq!(
        statuses.iter().filter(|s| **s == 200).count(),
        2,
        "{statuses:?}"
    );
}

// ---- Reliability: byte-bounded cache --------------------------------------------------

#[tokio::test]
async fn a_cache_bounded_by_bytes_serves_hits() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway_with(
        &upstream,
        "[cache]\nmax_bytes = 1048576\nttl_secs = 60\n",
        vec![],
    )
    .await;

    let first = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(cache_header(&first).as_deref(), Some("miss"));
    let second = gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    assert_eq!(cache_header(&second).as_deref(), Some("hit"));
    assert_eq!(upstream_calls(&upstream).await, 1);
}

#[tokio::test]
async fn setting_both_cache_bounds_stops_startup_with_a_clear_message() {
    let config = write_config(
        "127.0.0.1:0",
        "http://127.0.0.1:1",
        "",
        "\n[cache]\nmax_entries = 100\nmax_bytes = 1000\n",
    );
    let output = gateway_command(&config)
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("not both"), "stderr was: {stderr}");
}

// ---- Reliability: background usage writes and retention --------------------------------

/// A gateway config with metering on `db`, plus `usage_extra` lines in `[usage]`.
fn metered_config(
    listen: &str,
    upstream: &MockServer,
    db: &std::path::Path,
    usage_extra: &str,
) -> String {
    format!(
        "{}{}\n[usage]\nsqlite_path = \"{}\"\n{usage_extra}\n\n[admin]\napi_key_env = \"GW_TEST_ADMIN_KEY\"\n",
        gateway_header(listen),
        openai_provider("openai", upstream, "\"gpt-*\""),
        db.display()
    )
}

fn temp_db() -> (std::path::PathBuf, Vec<PathBuf>) {
    let db = std::env::temp_dir().join(format!("gw-e2e-{}.db", uuid::Uuid::new_v4()));
    let files = ["", "-wal", "-shm"]
        .iter()
        .map(|suffix| PathBuf::from(format!("{}{suffix}", db.display())))
        .collect();
    (db, files)
}

async fn admin_request_count(base: &str) -> u64 {
    let body: Value = reqwest::Client::new()
        .get(format!("{base}/admin/usage"))
        .bearer_auth(ADMIN_KEY)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    body["totals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["requests"].as_u64().unwrap())
        .sum()
}

#[tokio::test]
async fn queued_usage_is_written_out_on_graceful_shutdown() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let (db, cleanup) = temp_db();

    // First run: record some requests, then stop the gateway straight away.
    let first = spawn_captured(|listen| metered_config(listen, &upstream, &db, ""), "info").await;
    let http = reqwest::Client::new();
    for _ in 0..5 {
        let resp = http
            .post(format!("{}/v1/chat/completions", first.base))
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(false))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
    first.sigterm();
    let (exit, logs) = first.finish(Duration::from_secs(10)).await;
    assert!(exit.success(), "{exit:?}");
    assert!(logs.contains("usage writer closed"), "{logs}");

    // Second run on the same database: every request from the first run is there.
    let second = spawn_captured(|listen| metered_config(listen, &upstream, &db, ""), "warn").await;
    assert_eq!(admin_request_count(&second.base).await, 5);

    drop(second);
    for file in cleanup {
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn reports_include_requests_made_a_moment_ago_with_buffered_writes() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let (db, cleanup) = temp_db();
    let gw = spawn_captured(|listen| metered_config(listen, &upstream, &db, ""), "warn").await;
    let http = reqwest::Client::new();

    // Each request is followed at once by a report: the report must already
    // include it, even though the write happens in the background.
    for expected in 1..=6u64 {
        let resp = http
            .post(format!("{}/v1/chat/completions", gw.base))
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(false))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(admin_request_count(&gw.base).await, expected);
    }

    drop(gw);
    for file in cleanup {
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn usage_can_still_be_written_synchronously() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let (db, cleanup) = temp_db();
    let gw = spawn_captured(
        |listen| metered_config(listen, &upstream, &db, "write_buffer = 0"),
        "warn",
    )
    .await;

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(GATEWAY_KEY)
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(admin_request_count(&gw.base).await, 1);

    drop(gw);
    for file in cleanup {
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn the_retention_task_runs_at_startup() {
    let upstream = MockServer::start().await;
    let (db, cleanup) = temp_db();
    let gw = spawn_captured(
        |listen| metered_config(listen, &upstream, &db, "retention_days = 30"),
        "debug",
    )
    .await;
    // The pruner's first pass is immediate; give it a moment, then read the log.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let logs = gw.kill().await;

    assert!(
        logs.contains("usage retention: nothing to delete"),
        "{logs}"
    );
    for file in cleanup {
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn invalid_usage_settings_stop_startup() {
    for (bad, expected) in [
        ("retention_days = 0", "retention_days"),
        ("write_buffer = 99999999", "write_buffer"),
    ] {
        let (db, _) = temp_db();
        let upstream_url = "http://127.0.0.1:1";
        let config = write_config(
            "127.0.0.1:0",
            upstream_url,
            "",
            &format!("\n[usage]\nsqlite_path = \"{}\"\n{bad}\n", db.display()),
        );
        let output = gateway_command(&config)
            .output()
            .await
            .expect("run gateway binary");
        let _ = std::fs::remove_file(&config);

        assert!(!output.status.success(), "{bad}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "stderr was: {stderr}");
    }
}

// ---- Observability: Prometheus metrics -----------------------------------------------

const METRICS_SECTION: &str = "\n[metrics]\napi_key_env = \"GW_TEST_METRICS_KEY\"\n";

async fn scrape(gw: &TestGateway, key: Option<&str>) -> reqwest::Response {
    let mut req = gw.http.get(format!("{}/metrics", gw.base));
    if let Some(key) = key {
        req = req.bearer_auth(key);
    }
    req.send().await.expect("gateway reachable")
}

async fn metrics_text(gw: &TestGateway) -> String {
    let resp = scrape(gw, Some(METRICS_KEY)).await;
    assert_eq!(resp.status(), 200);
    resp.text().await.unwrap()
}

/// The value of the sample whose series (name plus labels) is exactly `series`.
fn metric(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .find(|l| l.starts_with(series) && l[series.len()..].starts_with(' '))
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse().ok())
}

#[tokio::test]
async fn metrics_need_the_configured_key() {
    let upstream = MockServer::start().await;
    let gw = single_provider_gateway(&upstream, METRICS_SECTION).await;

    // No key, a wrong key, and a client's gateway key are all refused.
    for key in [None, Some("wrong"), Some(GATEWAY_KEY)] {
        let resp = scrape(&gw, key).await;
        assert_eq!(resp.status(), 401, "key = {key:?}");
    }
    let ok = scrape(&gw, Some(METRICS_KEY)).await;
    assert_eq!(ok.status(), 200);
    assert_eq!(
        ok.headers()["content-type"],
        "text/plain; version=0.0.4; charset=utf-8"
    );
}

#[tokio::test]
async fn there_is_no_metrics_endpoint_unless_configured() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;
    assert_eq!(scrape(&gw, Some(METRICS_KEY)).await.status(), 404);
}

#[tokio::test]
async fn without_a_key_the_endpoint_is_open_and_the_startup_log_warns() {
    let upstream = MockServer::start().await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}\n[metrics]\n",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "warn",
    )
    .await;

    let resp = reqwest::Client::new()
        .get(format!("{}/metrics", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let logs = gw.kill().await;
    assert!(
        logs.contains("/metrics endpoint has no api_key_env"),
        "{logs}"
    );
}

#[tokio::test]
async fn traffic_shows_up_in_http_cache_provider_and_usage_series() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_with_providers_and_usage(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        &format!("{CACHE_CONFIG}{METRICS_SECTION}"),
    )
    .await;

    // One miss, one hit, one bad key, one unknown model.
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), deterministic_body(false))
            .await
            .status(),
        200
    );
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), deterministic_body(false))
            .await
            .status(),
        200
    );
    assert_eq!(gw.chat(Some("wrong"), chat_body(false)).await.status(), 401);
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body_for("mystery"))
            .await
            .status(),
        404
    );

    let t = metrics_text(&gw).await;
    let chat = |status: &str| {
        format!("gateway_http_requests_total{{method=\"POST\",route=\"/v1/chat/completions\",status=\"{status}\"}}")
    };
    assert_eq!(metric(&t, &chat("200")), Some(2.0));
    assert_eq!(metric(&t, &chat("401")), Some(1.0));
    assert_eq!(metric(&t, &chat("404")), Some(1.0));
    assert_eq!(
        metric(
            &t,
            "gateway_http_request_duration_seconds_count{route=\"/v1/chat/completions\"}"
        ),
        Some(4.0)
    );
    assert_eq!(metric(&t, "gateway_auth_failures_total"), Some(1.0));

    let cache = |result: &str| {
        format!("gateway_cache_requests_total{{client=\"test-client\",result=\"{result}\"}}")
    };
    assert_eq!(metric(&t, &cache("miss")), Some(1.0));
    assert_eq!(metric(&t, &cache("hit")), Some(1.0));
    assert_eq!(
        metric(&t, &cache("bypass")),
        Some(1.0),
        "the uncacheable unknown-model request"
    );

    // Only the miss called the provider.
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempts_total{outcome=\"success\",provider=\"secondary\"}"
        ),
        Some(1.0)
    );
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempt_duration_seconds_count{provider=\"secondary\"}"
        ),
        Some(1.0)
    );

    // Tokens count for the hit too (it served them); only the real call costs money.
    let tokens = |direction: &str| {
        format!("gateway_tokens_total{{client=\"test-client\",direction=\"{direction}\",provider=\"secondary\"}}")
    };
    assert_eq!(metric(&t, &tokens("prompt")), Some(18.0));
    assert_eq!(metric(&t, &tokens("completion")), Some(14.0));
    let cost = metric(
        &t,
        "gateway_cost_usd_total{client=\"test-client\",provider=\"secondary\"}",
    )
    .unwrap();
    assert!((cost - 23e-6).abs() < 1e-12, "cost was {cost}");

    assert_eq!(metric(&t, "gateway_usage_records_dropped_total"), Some(0.0));
    assert!(metric(&t, "gateway_uptime_seconds").is_some());
}

#[tokio::test]
async fn counters_only_go_up_between_scrapes() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(&upstream, METRICS_SECTION).await;
    let series = "gateway_http_requests_total{method=\"POST\",route=\"/v1/chat/completions\",status=\"200\"}";

    let mut last = 0.0;
    for _ in 0..3 {
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
        let now = metric(&metrics_text(&gw).await, series).unwrap();
        assert!(now > last, "{now} should exceed {last}");
        last = now;
    }
}

#[tokio::test]
async fn unknown_urls_cannot_create_new_series() {
    let upstream = MockServer::start().await;
    let gw = single_provider_gateway(&upstream, METRICS_SECTION).await;

    for path in [
        "/nope",
        "/a/b/c",
        "/v1/chat/completions/extra",
        "/wp-admin/x.php",
    ] {
        gw.http
            .get(format!("{}{path}", gw.base))
            .send()
            .await
            .unwrap();
    }

    let t = metrics_text(&gw).await;
    assert_eq!(
        metric(
            &t,
            "gateway_http_requests_total{method=\"GET\",route=\"unmatched\",status=\"404\"}"
        ),
        Some(4.0)
    );
    for probed in ["nope", "wp-admin", "extra"] {
        assert!(
            !t.contains(probed),
            "raw path `{probed}` leaked into a label"
        );
    }
}

#[tokio::test]
async fn rate_limiting_and_failed_provider_calls_are_counted() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway_full(
        &upstream,
        "rate_limit = { requests_per_minute = 1, burst = 2 }",
        METRICS_SECTION,
        vec![],
    )
    .await;

    for _ in 0..2 {
        assert_eq!(
            gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
            200
        );
    }
    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        429
    );

    let t = metrics_text(&gw).await;
    assert_eq!(
        metric(&t, "gateway_rate_limited_total{client=\"test-client\"}"),
        Some(1.0)
    );
    assert_eq!(
        metric(&t, "gateway_http_requests_total{method=\"POST\",route=\"/v1/chat/completions\",status=\"429\"}"),
        Some(1.0)
    );
}

#[tokio::test]
async fn retries_failures_skips_and_open_circuits_are_visible() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(
        &primary,
        &secondary,
        &format!("{}{METRICS_SECTION}", resilience(QUICK_BREAKER)),
    )
    .await;

    // Two failures open the primary's circuit; the third request skips it.
    for _ in 0..3 {
        assert_eq!(
            gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
            200
        );
    }

    let t = metrics_text(&gw).await;
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempts_total{outcome=\"transient\",provider=\"primary\"}"
        ),
        Some(2.0)
    );
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempts_total{outcome=\"success\",provider=\"secondary\"}"
        ),
        Some(3.0)
    );
    assert_eq!(
        metric(&t, "gateway_provider_skipped_total{provider=\"primary\"}"),
        Some(1.0)
    );
    assert_eq!(
        metric(&t, "gateway_provider_circuit_open{provider=\"primary\"}"),
        Some(1.0)
    );
    assert_eq!(
        metric(&t, "gateway_provider_circuit_open{provider=\"secondary\"}"),
        Some(0.0)
    );
}

#[tokio::test]
async fn provider_retries_are_counted() {
    let upstream = MockServer::start().await;
    mock_sequence(
        &upstream,
        status_response(503, ERROR_503),
        1,
        status_response(200, COMPLETION),
    )
    .await;
    let gw = single_provider_gateway(
        &upstream,
        &format!("{}{METRICS_SECTION}", resilience("retries = 1")),
    )
    .await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        200
    );

    let t = metrics_text(&gw).await;
    assert_eq!(
        metric(&t, "gateway_provider_retries_total{provider=\"openai\"}"),
        Some(1.0)
    );
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempts_total{outcome=\"transient\",provider=\"openai\"}"
        ),
        Some(1.0)
    );
    assert_eq!(
        metric(
            &t,
            "gateway_provider_attempts_total{outcome=\"success\",provider=\"openai\"}"
        ),
        Some(1.0)
    );
}

#[tokio::test]
async fn a_metrics_key_shared_with_a_client_stops_startup() {
    let config = write_config(
        "127.0.0.1:0",
        "http://127.0.0.1:1",
        "",
        "\n[metrics]\napi_key_env = \"GW_TEST_KEY\"\n",
    );
    let output = gateway_command(&config)
        .output()
        .await
        .expect("run gateway binary");
    let _ = std::fs::remove_file(&config);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("[metrics]") && stderr.contains("differ"),
        "stderr was: {stderr}"
    );
}

// ---- Observability: readiness --------------------------------------------------------

#[tokio::test]
async fn ready_needs_no_key_and_reports_each_check() {
    let upstream = MockServer::start().await;
    let gw =
        start_with_providers_and_usage(&[openai_provider("openai", &upstream, "\"gpt-*\"")], "")
            .await;

    // No credentials: load balancers and orchestrators cannot send any.
    let resp = gw
        .http
        .get(format!("{}/ready", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        body,
        serde_json::json!({ "status": "ready", "checks": { "usage_database": "ok" } })
    );
}

#[tokio::test]
async fn ready_without_a_database_has_nothing_to_check() {
    let upstream = MockServer::start().await;
    let gw = start_gateway(&upstream).await;

    let resp = gw
        .http
        .get(format!("{}/ready", gw.base))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body, serde_json::json!({ "status": "ready", "checks": {} }));
}

#[tokio::test]
async fn probes_stay_out_of_the_info_log_but_appear_in_metrics() {
    let upstream = MockServer::start().await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}{METRICS_SECTION}",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\"")
            )
        },
        "info",
    )
    .await;

    let client = reqwest::Client::new();
    for _ in 0..3 {
        client
            .get(format!("{}/ready", gw.base))
            .send()
            .await
            .unwrap();
        client
            .get(format!("{}/health", gw.base))
            .send()
            .await
            .unwrap();
    }
    let t = client
        .get(format!("{}/metrics", gw.base))
        .bearer_auth(METRICS_KEY)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(
        metric(
            &t,
            "gateway_http_requests_total{method=\"GET\",route=\"/ready\",status=\"200\"}"
        ),
        Some(3.0)
    );

    let logs = gw.kill().await;
    assert!(
        !logs.contains("/ready"),
        "readiness probes were access-logged:\n{logs}"
    );
    assert!(
        !logs.contains("/health"),
        "health probes were access-logged:\n{logs}"
    );
}

// ---- Observability: OpenTelemetry tracing ------------------------------------------

use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value as OtelValue;
use prost::Message;

/// A span as the collector received it, flattened for easy assertions.
#[derive(Debug, Clone)]
struct ExportedSpan {
    name: String,
    service: String,
    trace_id: String,
    span_id: String,
    parent_span_id: String,
    kind: i32,
    /// `STATUS_CODE_ERROR` is 2.
    status_code: i32,
    /// Number of span events (exported log lines); the gateway sends none.
    events: usize,
    attrs: std::collections::HashMap<String, String>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A fake OTLP/HTTP collector that accepts every export.
async fn collector() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/traces"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    server
}

/// Every span the collector has received so far, decoded from protobuf.
async fn exported(collector: &MockServer) -> Vec<ExportedSpan> {
    let mut out = Vec::new();
    for req in collector.received_requests().await.unwrap_or_default() {
        let batch = ExportTraceServiceRequest::decode(req.body.as_slice())
            .expect("gateway sent valid OTLP protobuf");
        for resource in batch.resource_spans {
            let service = resource
                .resource
                .iter()
                .flat_map(|r| &r.attributes)
                .find(|kv| kv.key == "service.name")
                .and_then(|kv| kv.value.as_ref())
                .and_then(|v| match &v.value {
                    Some(OtelValue::StringValue(s)) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            for scope in resource.scope_spans {
                for span in scope.spans {
                    let attrs = span
                        .attributes
                        .iter()
                        .filter_map(|kv| {
                            let v = match kv.value.as_ref()?.value.as_ref()? {
                                OtelValue::StringValue(s) => s.clone(),
                                OtelValue::IntValue(i) => i.to_string(),
                                OtelValue::BoolValue(b) => b.to_string(),
                                OtelValue::DoubleValue(d) => d.to_string(),
                                _ => return None,
                            };
                            Some((kv.key.clone(), v))
                        })
                        .collect();
                    out.push(ExportedSpan {
                        name: span.name,
                        service: service.clone(),
                        trace_id: hex(&span.trace_id),
                        span_id: hex(&span.span_id),
                        parent_span_id: hex(&span.parent_span_id),
                        kind: span.kind,
                        status_code: span.status.map_or(0, |s| s.code),
                        events: span.events.len(),
                        attrs,
                    });
                }
            }
        }
    }
    out
}

/// Polls until at least `count` spans named `name` have arrived (or panics).
async fn wait_for_spans(collector: &MockServer, name: &str, count: usize) -> Vec<ExportedSpan> {
    for _ in 0..100 {
        let spans = exported(collector).await;
        let matching = spans.iter().filter(|s| s.name == name).count();
        if matching >= count {
            return spans;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!(
        "expected {count} `{name}` span(s); the collector has: {:?}",
        exported(collector)
            .await
            .iter()
            .map(|s| &s.name)
            .collect::<Vec<_>>()
    );
}

/// Gives the batch exporter time to send anything it was going to send.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(800)).await;
}

fn tracing_section(collector: &MockServer, extra: &str) -> String {
    format!(
        "\n[tracing]\notlp_endpoint = \"{}\"\n{extra}\n",
        collector.uri()
    )
}

fn by_name<'a>(spans: &'a [ExportedSpan], name: &str) -> Vec<&'a ExportedSpan> {
    spans.iter().filter(|s| s.name == name).collect()
}

const REQUEST_SPAN: &str = "POST /v1/chat/completions";

#[tokio::test]
async fn a_request_becomes_a_trace_with_provider_and_cache_children() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_with_providers_and_usage(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        &format!(
            "{CACHE_CONFIG}{}",
            tracing_section(&collector, "service_name = \"gw-e2e\"")
        ),
    )
    .await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), deterministic_body(false))
            .await
            .status(),
        200
    );

    let spans = wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    let spans = if by_name(&spans, "provider.call").is_empty() {
        wait_for_spans(&collector, "provider.call", 1).await
    } else {
        spans
    };
    let request = by_name(&spans, REQUEST_SPAN)[0];
    let provider = by_name(&spans, "provider.call")[0];
    let cache = by_name(&spans, "cache.lookup")[0];

    // One trace, with the request as root and the others beneath it.
    assert_eq!(provider.trace_id, request.trace_id);
    assert_eq!(cache.trace_id, request.trace_id);
    assert_eq!(provider.parent_span_id, request.span_id);
    assert_eq!(cache.parent_span_id, request.span_id);
    assert_eq!(request.parent_span_id, "", "a fresh trace has no parent");

    // Log lines are never exported as span events: their text can quote prompts.
    assert!(spans.iter().all(|s| s.events == 0), "{spans:?}");

    assert_eq!(request.service, "gw-e2e");
    assert_eq!(request.kind, 2, "SPAN_KIND_SERVER");
    assert_eq!(request.attrs["http.route"], "/v1/chat/completions");
    assert_eq!(request.attrs["http.request.method"], "POST");
    assert_eq!(request.attrs["http.response.status_code"], "200");
    assert_eq!(request.attrs["client"], "test-client");
    assert!(request.attrs.contains_key("request_id"));
    assert_eq!(request.status_code, 0, "a 200 is not an error");

    assert_eq!(provider.kind, 3, "SPAN_KIND_CLIENT");
    assert_eq!(provider.attrs["provider"], "secondary");
    assert_eq!(provider.attrs["outcome"], "success");
    assert_eq!(provider.attrs["attempt"], "1");
    assert_eq!(cache.attrs["result"], "miss");
}

#[tokio::test]
async fn a_cache_hit_has_no_provider_span() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_with_providers_and_usage(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        &format!("{CACHE_CONFIG}{}", tracing_section(&collector, "")),
    )
    .await;

    gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;
    gw.chat(Some(GATEWAY_KEY), deterministic_body(false)).await;

    wait_for_spans(&collector, REQUEST_SPAN, 2).await;
    let spans = wait_for_spans(&collector, "cache.lookup", 2).await;
    let mut results: Vec<_> = by_name(&spans, "cache.lookup")
        .iter()
        .map(|s| s.attrs["result"].clone())
        .collect();
    results.sort();
    assert_eq!(results, ["hit", "miss"]);
    assert_eq!(
        by_name(&spans, "provider.call").len(),
        1,
        "only the miss called the provider"
    );
}

#[tokio::test]
async fn retries_and_fallbacks_are_separate_attempt_spans() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;
    let collector = collector().await;
    mock_openai_status(&primary, 503, ERROR_503).await;
    mock_openai_status(&secondary, 200, COMPLETION).await;
    let gw = fallback_gateway(&primary, &secondary, &tracing_section(&collector, "")).await;

    assert_eq!(
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status(),
        200
    );

    let spans = wait_for_spans(&collector, "provider.call", 2).await;
    let calls = by_name(&spans, "provider.call");
    let mut seen: Vec<_> = calls
        .iter()
        .map(|s| {
            (
                s.attrs["provider"].clone(),
                s.attrs["outcome"].clone(),
                s.status_code,
            )
        })
        .collect();
    seen.sort();
    assert_eq!(
        seen,
        [
            ("primary".to_owned(), "transient".to_owned(), 2),
            ("secondary".to_owned(), "success".to_owned(), 0),
        ]
    );
    // Both hang off the same request span.
    assert_eq!(calls[0].parent_span_id, calls[1].parent_span_id);
}

#[tokio::test]
async fn a_failed_request_is_marked_as_an_error() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_openai_status(&upstream, 503, ERROR_503).await;
    let gw = single_provider_gateway(&upstream, &tracing_section(&collector, "")).await;

    let status = gw
        .chat(Some(GATEWAY_KEY), chat_body(false))
        .await
        .status()
        .as_u16();
    assert!(status >= 500, "status was {status}");

    let spans = wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    let request = by_name(&spans, REQUEST_SPAN)[0];
    assert_eq!(request.status_code, 2, "5xx responses are errors");
    assert_eq!(
        request.attrs["http.response.status_code"],
        status.to_string()
    );
}

#[tokio::test]
async fn an_incoming_traceparent_continues_the_callers_trace() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(&upstream, &tracing_section(&collector, "")).await;

    let trace_id = "4bf92f3577b34da6a3ce929d0e0e4736";
    let caller_span = "00f067aa0ba902b7";
    let traceparent = format!("00-{trace_id}-{caller_span}-01");
    gw.chat_with_headers(
        Some(GATEWAY_KEY),
        &[("traceparent", &traceparent)],
        chat_body(false),
    )
    .await;

    let spans = wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    let request = by_name(&spans, REQUEST_SPAN)[0];
    assert_eq!(request.trace_id, trace_id);
    assert_eq!(request.parent_span_id, caller_span);
}

#[tokio::test]
async fn a_caller_that_did_not_sample_is_not_traced() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(&upstream, &tracing_section(&collector, "")).await;

    // Flags `00`: the caller decided not to record this trace. ParentBased
    // sampling honours that even though sample_ratio is 1.0.
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00";
    gw.chat_with_headers(
        Some(GATEWAY_KEY),
        &[("traceparent", traceparent)],
        chat_body(false),
    )
    .await;

    settle().await;
    assert!(exported(&collector).await.is_empty());
}

#[tokio::test]
async fn sample_ratio_zero_records_no_new_traces_but_follows_sampled_callers() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(
        &upstream,
        &tracing_section(&collector, "sample_ratio = 0.0"),
    )
    .await;

    for _ in 0..5 {
        gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    }
    settle().await;
    assert!(
        exported(&collector).await.is_empty(),
        "nothing is sampled at 0.0"
    );

    // A caller that did sample still gets its trace continued.
    let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    gw.chat_with_headers(
        Some(GATEWAY_KEY),
        &[("traceparent", traceparent)],
        chat_body(false),
    )
    .await;
    let spans = wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    assert_eq!(
        by_name(&spans, REQUEST_SPAN)[0].trace_id,
        "0af7651916cd43dd8448eb211c80319c"
    );
}

#[tokio::test]
async fn probes_and_scrapes_are_not_traced() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(
        &upstream,
        &format!("{METRICS_SECTION}{}", tracing_section(&collector, "")),
    )
    .await;

    for _ in 0..3 {
        for path in ["/health", "/ready"] {
            gw.http
                .get(format!("{}{path}", gw.base))
                .send()
                .await
                .unwrap();
        }
        scrape(&gw, Some(METRICS_KEY)).await;
    }
    gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;

    let spans = wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    settle().await;
    let spans = exported(&collector)
        .await
        .into_iter()
        .chain(spans)
        .collect::<Vec<_>>();
    let routes: std::collections::HashSet<_> = spans
        .iter()
        .filter(|s| s.name != "provider.call" && s.name != "cache.lookup")
        .map(|s| s.name.clone())
        .collect();
    assert_eq!(
        routes,
        [REQUEST_SPAN.to_owned()].into(),
        "only the chat request is traced"
    );
}

#[tokio::test]
async fn prompts_responses_and_keys_never_appear_in_exported_traces() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(&upstream, &tracing_section(&collector, "")).await;

    let secret_prompt = "zebra-quartz-prompt-7731 jane.doe@example.com";
    let body = serde_json::json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": secret_prompt }],
    });
    gw.chat(Some(GATEWAY_KEY), body).await;
    // A failure path too: its error text may quote the request.
    gw.chat(Some("not-a-real-key"), chat_body(false)).await;

    wait_for_spans(&collector, "provider.call", 1).await;
    settle().await;

    let mut everything = Vec::new();
    for req in collector.received_requests().await.unwrap() {
        everything.extend_from_slice(&req.body);
    }
    assert!(!everything.is_empty());
    let text = String::from_utf8_lossy(&everything);
    // Positive control: the scan can see real content (the model name is an
    // attribute), so "not found" below means something.
    assert!(text.contains("gpt-4o-mini"), "decoded export looks empty");
    for needle in [
        "zebra-quartz-prompt-7731",
        "jane.doe@example.com",
        GATEWAY_KEY,
        UPSTREAM_KEY,
        "not-a-real-key",
        "Hello", // text of the canned completion
    ] {
        assert!(
            !text.contains(needle),
            "`{needle}` leaked into exported traces"
        );
    }
}

#[tokio::test]
async fn export_headers_from_the_environment_are_sent_to_the_collector() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = single_provider_gateway(
        &upstream,
        &tracing_section(&collector, "headers_env = \"GW_TEST_OTLP_HEADERS\""),
    )
    .await;

    gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    wait_for_spans(&collector, REQUEST_SPAN, 1).await;

    let received = collector.received_requests().await.unwrap();
    assert!(!received.is_empty());
    for req in &received {
        assert_eq!(req.headers["x-test-token"], "otlp-secret-token");
        assert_eq!(req.headers["content-type"], "application/x-protobuf");
    }
}

#[tokio::test]
async fn no_tracing_section_means_no_exports_at_all() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = start_gateway(&upstream).await;

    gw.chat(Some(GATEWAY_KEY), chat_body(false)).await;
    settle().await;
    assert!(collector.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn shutdown_flushes_spans_that_are_still_buffered() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = spawn_captured_with_env(
        |listen| {
            format!(
                "{}{}{}",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\""),
                tracing_section(&collector, ""),
            )
        },
        "info",
        // Ten minutes: only the flush at shutdown can deliver the spans.
        &[("OTEL_BSP_SCHEDULE_DELAY", "600000")],
    )
    .await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(GATEWAY_KEY)
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    settle().await;
    assert!(
        exported(&collector).await.is_empty(),
        "the batch timer is far in the future, so nothing is sent yet"
    );

    gw.sigterm();
    let (status, logs) = gw.finish(Duration::from_secs(15)).await;
    assert!(status.success(), "{logs}");
    assert!(logs.contains("trace exporter flushed"), "{logs}");
    let spans = exported(&collector).await;
    assert!(by_name(&spans, REQUEST_SPAN).len() == 1, "{spans:?}");
}

#[tokio::test]
async fn an_unreachable_collector_never_fails_requests_or_blocks_shutdown() {
    let upstream = MockServer::start().await;
    mock_upstream_chat(&upstream, json_response(COMPLETION)).await;
    let gw = spawn_captured(
        |listen| {
            format!(
                "{}{}\n[tracing]\notlp_endpoint = \"http://127.0.0.1:1\"\n",
                gateway_header(listen),
                openai_provider("openai", &upstream, "\"gpt-*\""),
            )
        },
        "warn",
    )
    .await;

    let client = reqwest::Client::new();
    for _ in 0..3 {
        let resp = client
            .post(format!("{}/v1/chat/completions", gw.base))
            .bearer_auth(GATEWAY_KEY)
            .json(&chat_body(false))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "tracing trouble must not fail requests");
    }
    settle().await;

    gw.sigterm();
    let started = std::time::Instant::now();
    let (status, logs) = gw.finish(Duration::from_secs(20)).await;
    assert!(status.success(), "{logs}");
    assert!(
        started.elapsed() < Duration::from_secs(12),
        "shutdown took {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn bad_tracing_settings_stop_startup() {
    for (body, needle) in [
        ("otlp_endpoint = \"not a url\"", "otlp_endpoint"),
        (
            "otlp_endpoint = \"http://c:4318\"\nsample_ratio = 2.0",
            "sample_ratio",
        ),
    ] {
        let config = write_config(
            "127.0.0.1:0",
            "http://127.0.0.1:1",
            "",
            &format!("\n[tracing]\n{body}\n"),
        );
        let output = gateway_command(&config)
            .output()
            .await
            .expect("run gateway binary");
        let _ = std::fs::remove_file(&config);

        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("[tracing]") && stderr.contains(needle),
            "stderr was: {stderr}"
        );
    }
}

#[tokio::test]
async fn provider_error_text_that_quotes_the_prompt_stays_out_of_traces() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    // Providers sometimes echo part of the request in their error message.
    let error = r#"{"error":{"message":"invalid input near: zebra-quartz-prompt-9921","type":"invalid_request_error"}}"#;
    mock_openai_status(&upstream, 400, error).await;
    let gw = single_provider_gateway(&upstream, &tracing_section(&collector, "")).await;

    let status = gw.chat(Some(GATEWAY_KEY), chat_body(false)).await.status();
    assert_eq!(status, 400);

    let spans = wait_for_spans(&collector, "provider.call", 1).await;
    let call = by_name(&spans, "provider.call")[0];
    // Positive control: the failure *was* recorded, as a kind only.
    assert_eq!(call.attrs["outcome"], "rejected");
    assert_eq!(call.status_code, 2);

    settle().await;
    let mut everything = Vec::new();
    for req in collector.received_requests().await.unwrap() {
        everything.extend_from_slice(&req.body);
    }
    assert!(
        !String::from_utf8_lossy(&everything).contains("zebra-quartz-prompt-9921"),
        "provider error text reached the trace"
    );
}

#[tokio::test]
async fn a_streamed_request_is_traced_without_caching_or_leaking_chunks() {
    let upstream = MockServer::start().await;
    let collector = collector().await;
    mock_upstream_chat(&upstream, sse_response(STREAM)).await;
    let gw = start_with_providers_and_usage(
        &[openai_provider("secondary", &upstream, "\"gpt-*\"")],
        &format!("{CACHE_CONFIG}{}", tracing_section(&collector, "")),
    )
    .await;

    let resp = gw.chat(Some(GATEWAY_KEY), chat_body(true)).await;
    assert_eq!(resp.status(), 200);
    let streamed = resp.text().await.unwrap();
    assert!(
        streamed.contains("data:"),
        "the client still gets its stream"
    );

    wait_for_spans(&collector, REQUEST_SPAN, 1).await;
    let spans = wait_for_spans(&collector, "provider.call", 1).await;
    let request = by_name(&spans, REQUEST_SPAN)[0];
    let call = by_name(&spans, "provider.call")[0];
    assert_eq!(call.trace_id, request.trace_id);
    assert_eq!(call.parent_span_id, request.span_id);
    assert_eq!(call.attrs["outcome"], "success");
    // Streams never use the cache, and the cache stage is not entered for them.
    assert!(by_name(&spans, "cache.lookup").is_empty());

    settle().await;
    let mut everything = Vec::new();
    for req in collector.received_requests().await.unwrap() {
        everything.extend_from_slice(&req.body);
    }
    // Text the model streamed back must not be in the exported trace. Take the
    // first chunk that actually has content (the opening one is empty) and
    // fail loudly if the fixture has none, so this check cannot go vacuous.
    let streamed_word = STREAM
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find_map(|v| {
            v["choices"][0]["delta"]["content"]
                .as_str()
                .filter(|c| !c.trim().is_empty())
                .map(str::to_owned)
        })
        .expect("the stream fixture has a content chunk");
    assert!(
        !String::from_utf8_lossy(&everything).contains(streamed_word.trim()),
        "streamed text `{streamed_word}` leaked into the trace"
    );
}
