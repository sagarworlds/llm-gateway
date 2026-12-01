//! End-to-end tests for Phase 1 (pass-through proxy).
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

const COMPLETION: &str = include_str!("fixtures/chat_completion.json");
const STREAM: &str = include_str!("fixtures/chat_stream.sse");
const STREAM_TRUNCATED: &str = include_str!("fixtures/chat_stream_truncated.sse");
const ERROR_503: &str = include_str!("fixtures/upstream_error_503.json");

/// A running gateway process, killed (and its config removed) on drop.
struct TestGateway {
    base: String,
    config_path: PathBuf,
    _child: Child,
    http: reqwest::Client,
}

impl Drop for TestGateway {
    fn drop(&mut self) {
        // Best effort: the temp config holds no secrets (keys come from env).
        let _ = std::fs::remove_file(&self.config_path);
    }
}

fn config_toml(listen: &str, upstream: &str) -> String {
    format!(
        r#"
[server]
listen = "{listen}"

[[clients]]
id = "test-client"
api_key_env = "GW_TEST_KEY"

[[providers]]
name = "openai"
kind = "openai"
base_url = "{upstream}/v1"
api_key_env = "GW_TEST_UPSTREAM_KEY"
models = ["gpt-*"]
timeout_secs = 5
"#
    )
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn write_config(listen: &str, upstream: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("gw-e2e-{}.toml", uuid::Uuid::new_v4()));
    std::fs::write(&path, config_toml(listen, upstream)).expect("write config");
    path
}

fn gateway_command(config: &PathBuf) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gateway-server"));
    cmd.arg(config)
        .env("GW_TEST_KEY", GATEWAY_KEY)
        .env("GW_TEST_UPSTREAM_KEY", UPSTREAM_KEY)
        .env("RUST_LOG", "warn")
        .kill_on_drop(true)
        .stdin(Stdio::null());
    cmd
}

async fn start_gateway(upstream: &MockServer) -> TestGateway {
    let listen = format!("127.0.0.1:{}", free_port());
    let config_path = write_config(&listen, &upstream.uri());
    let child = gateway_command(&config_path)
        .spawn()
        .expect("spawn gateway binary");
    let gw = TestGateway {
        base: format!("http://{listen}"),
        config_path,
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
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&body);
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
    let config = write_config("127.0.0.1:0", "http://127.0.0.1:1");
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
