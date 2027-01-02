//! `AGENT-PROXY` — proxy transport request, event reconstruction and failure behavior.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt as _;
use ovo_ai::agent_proxy::{ProxyStreamOptions, stream_proxy};
use ovo_ai::http::client::{HttpClient, HttpClientConfig, MAX_ERROR_BODY_BYTES};
use ovo_ai::http::sse::MAX_SSE_LINE_BYTES;
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, Transport};
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_ai::types::tool::ToolChoice;
use ovo_testkit::support::{js_value_eq, vector, vector_cases};
use proptest::prelude::*;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PREMATURE_EOF: &str = "Connection closed by proxy server before the response completed";

static MARKER_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn generated_marker() -> String {
    format!(
        "generated-proxy-marker-{}",
        MARKER_COUNTER.fetch_add(1, Ordering::SeqCst)
    )
}

fn vectors() -> serde_json::Value {
    vector("vectors/agent/proxy.json")
}

fn vector_case(name: &str) -> serde_json::Value {
    vector_cases("vectors/agent/proxy.json")
        .into_iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("vector case {name}"))
}

fn model() -> Model {
    serde_json::from_value(vectors()["model"].clone())
        .unwrap_or_else(|error| panic!("model: {error}"))
}

fn context() -> Context {
    serde_json::from_value(vectors()["context"].clone())
        .unwrap_or_else(|error| panic!("context: {error}"))
}

fn object(value: &serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    value
        .as_object()
        .unwrap_or_else(|| panic!("object"))
        .clone()
}

fn proxy_options_for_url(proxy_url: url::Url, options: SimpleStreamOptions) -> ProxyStreamOptions {
    ProxyStreamOptions {
        proxy_url,
        auth_token: secrecy::SecretString::from(String::from("synthetic-proxy-token")),
        options,
    }
}

fn proxy_options(server: &MockServer, options: SimpleStreamOptions) -> ProxyStreamOptions {
    proxy_options_for_url(
        server
            .uri()
            .parse()
            .unwrap_or_else(|error| panic!("proxy url: {error}")),
        options,
    )
}

fn plain_proxy_options(server: &MockServer) -> ProxyStreamOptions {
    proxy_options(server, SimpleStreamOptions::default())
}

fn full_proxy_options(server: &MockServer) -> ProxyStreamOptions {
    let mut options = SimpleStreamOptions::default();
    options.base.temperature = Some(0.25);
    options.base.sampling_params = Some(object(&json!({"top_p":0.5,"nested":{"keep":true}})));
    options.base.max_tokens = Some(321);
    options.reasoning = Some(ThinkingLevel::High);
    options.base.cache_retention = Some(CacheRetention::Long);
    options.base.session_id = Some(String::from("session-1"));
    options.base.disable_continuation = Some(true);
    options.base.headers = Some(object(&json!({"x-trace":"abc","x-null":null})));
    options.base.metadata = Some(object(&json!({"trace":"meta"})));
    options.base.transport = Some(Transport::WebsocketCached);
    options.thinking_budgets = Some(ovo_ai::simple_options::ThinkingBudgets {
        minimal: Some(11),
        low: Some(22),
        medium: Some(33),
        high: Some(44),
    });
    options.base.max_retry_delay_ms = Some(1234.0);
    options.base.api_key = Some(secrecy::SecretString::from(String::from("provider-key")));
    options.base.env = Some(object(&json!({"PROVIDER_ENV":"secret"})));
    options.base.timeout_ms = Some(5_000);
    options.base.max_retries = Some(9);
    options.base.signal = Some(tokio_util::sync::CancellationToken::new());
    options.tool_choice = Some(ToolChoice::Auto);
    proxy_options(server, options)
}

const fn usage_json() -> &'static str {
    r#"{"input":3,"output":2,"cacheRead":1,"cacheWrite":0,"totalTokens":6,"cost":{"input":0.1,"output":0.2,"cacheRead":0.01,"cacheWrite":0.0,"total":0.31}}"#
}

fn done_line(reason: &str) -> String {
    format!(
        r#"data: {{"type":"done","reason":"{reason}","usage":{},"providerThinkingLevel":"high"}}"#,
        usage_json()
    )
}

fn line(json: &str) -> String {
    format!("data: {json}")
}

fn valid_proxy_body() -> String {
    vector_case("full-flow")["body"]
        .as_str()
        .unwrap_or_else(|| panic!("full-flow body"))
        .to_owned()
}

const fn event_type(event: &AssistantMessageEvent) -> &'static str {
    match event {
        AssistantMessageEvent::Start => "start",
        AssistantMessageEvent::TextStart { .. } => "text_start",
        AssistantMessageEvent::TextDelta { .. } => "text_delta",
        AssistantMessageEvent::TextEnd { .. } => "text_end",
        AssistantMessageEvent::ThinkingStart { .. } => "thinking_start",
        AssistantMessageEvent::ThinkingDelta { .. } => "thinking_delta",
        AssistantMessageEvent::ThinkingEnd { .. } => "thinking_end",
        AssistantMessageEvent::ToolcallStart { .. } => "toolcall_start",
        AssistantMessageEvent::ToolcallDelta { .. } => "toolcall_delta",
        AssistantMessageEvent::ToolcallEnd { .. } => "toolcall_end",
        AssistantMessageEvent::Done { .. } => "done",
        AssistantMessageEvent::Error { .. } => "error",
        _ => "unknown",
    }
}

struct Capture {
    event_types: Vec<&'static str>,
    events: Vec<serde_json::Value>,
    message: AssistantMessage,
}

fn comparable_message(message: &AssistantMessage, terminal_event: bool) -> serde_json::Value {
    let mut value = json!(message);
    let object = value
        .as_object_mut()
        .unwrap_or_else(|| panic!("assistant message serialization is an object"));
    object.insert(String::from("role"), json!("assistant"));
    object.insert(String::from("timestamp"), json!(0));
    if terminal_event {
        object.shift_remove("durationMs");
    } else if object.contains_key("durationMs") {
        object.insert(String::from("durationMs"), json!(0));
    }
    value
}

fn event_record(event: &AssistantMessageEvent, partial: &AssistantMessage) -> serde_json::Value {
    match event {
        AssistantMessageEvent::Done { reason } => json!({
            "type":"done",
            "reason":reason,
            "message":comparable_message(partial, true),
        }),
        AssistantMessageEvent::Error { reason, .. } => json!({
            "type":"error",
            "reason":reason,
            "error":comparable_message(partial, true),
        }),
        _ => {
            let mut value = json!(event);
            value["partialContent"] = json!(partial.content);
            value
        }
    }
}

async fn capture(mut stream: AssistantStream) -> Capture {
    let mut event_types = Vec::new();
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        event_types.push(event_type(&event));
        events.push(event_record(&event, stream.partial()));
    }
    Capture {
        event_types,
        events,
        message: stream.result().await,
    }
}

fn assert_matches_vector_case(capture: &Capture, case: &serde_json::Value) {
    let name = case["name"].as_str().unwrap_or_else(|| panic!("case name"));
    let actual_events = serde_json::Value::Array(capture.events.clone());
    assert!(
        js_value_eq(&actual_events, &case["events"]),
        "{name}: events differ\nactual: {actual_events}\nexpected: {}",
        case["events"]
    );
    let actual_message = comparable_message(&capture.message, false);
    assert!(
        js_value_eq(&actual_message, &case["message"]),
        "{name}: final message differs\nactual: {actual_message}\nexpected: {}",
        case["message"]
    );
}

fn spawn_proxy_with_model(model: Model, options: ProxyStreamOptions) -> AssistantStream {
    stream_proxy(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        model,
        normalize_context(&context()),
        options,
    )
    .unwrap_or_else(|error| panic!("proxy stream spawns: {error}"))
}

fn spawn_proxy(options: ProxyStreamOptions) -> AssistantStream {
    spawn_proxy_with_model(model(), options)
}

async fn wiremock_capture(status: u16, body: String) -> Capture {
    let (stream, _server) = wiremock_stream(status, body, "synthetic-proxy-token").await;
    capture(stream).await
}

async fn wiremock_message(status: u16, body: String) -> AssistantMessage {
    wiremock_capture(status, body).await.message
}

async fn wiremock_stream(status: u16, body: String, token: &str) -> (AssistantStream, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .respond_with(ResponseTemplate::new(status).set_body_string(body))
        .mount(&server)
        .await;
    let mut options = plain_proxy_options(&server);
    options.auth_token = secrecy::SecretString::from(String::from(token));
    let stream = spawn_proxy(options);
    (stream, server)
}

async fn assert_exact_request_and_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .and(header("authorization", "Bearer synthetic-proxy-token"))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(401).set_body_string(r#"{"error":"denied"}"#))
        .mount(&server)
        .await;

    let message = capture(spawn_proxy(full_proxy_options(&server)))
        .await
        .message;

    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "a structured proxy denial is terminal"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: denied"),
        "a structured error body supplies the proxy error text"
    );
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("requests"));
    assert_eq!(requests.len(), 1, "the proxy exchange is one POST");
    let full_flow = vector_case("full-flow");
    let expected_body = full_flow["requests"][0]["body"]
        .as_str()
        .unwrap_or_else(|| panic!("vector request body"));
    assert_eq!(
        requests[0].body,
        expected_body.as_bytes(),
        "request bytes match the upstream proxy envelope and twelve option fields"
    );
}

async fn assert_vector_replays() {
    for case in vector_cases("vectors/agent/proxy.json") {
        let status = u16::try_from(case["status"].as_u64().unwrap_or(200))
            .unwrap_or_else(|error| panic!("vector status: {error}"));
        let body = case["body"]
            .as_str()
            .unwrap_or_else(|| panic!("vector body"))
            .to_owned();
        let capture = wiremock_capture(status, body).await;
        assert_matches_vector_case(&capture, &case);
    }
}

async fn assert_eof_and_malformed() {
    let empty = wiremock_message(200, String::new()).await;
    assert_eq!(
        empty.error_message.as_deref(),
        Some(PREMATURE_EOF),
        "empty EOF"
    );

    let partial = [
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":0}"#),
        line(r#"{"type":"text_delta","contentIndex":0,"delta":"partial"}"#),
    ]
    .join("\n");
    let premature = wiremock_message(200, partial).await;
    assert_eq!(
        premature.error_message.as_deref(),
        Some(PREMATURE_EOF),
        "EOF before terminal"
    );

    let malformed = format!(
        "{}\n{}\ndata: {{bad}}\n",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":0}"#)
    );
    let malformed = wiremock_message(200, malformed).await;
    assert_eq!(
        malformed.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "a malformed frame is terminal"
    );
    assert!(
        malformed
            .error_message
            .as_deref()
            .is_some_and(|error| !error.is_empty()),
        "malformed frame terminates in band"
    );
}

async fn assert_invalid_indices() {
    let sparse = format!(
        "{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":1}"#),
        done_line("stop")
    );
    let sparse = wiremock_message(200, sparse).await;
    assert!(
        sparse
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("contentIndex 1")),
        "sparse content index terminates in band: {sparse:?}"
    );

    let wrong_kind = format!(
        "{}\n{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":0}"#),
        line(r#"{"type":"thinking_delta","contentIndex":0,"delta":"wrong"}"#),
        done_line("stop")
    );
    let wrong_kind = wiremock_message(200, wrong_kind).await;
    assert_eq!(
        wrong_kind.error_message.as_deref(),
        Some("Received thinking_delta for non-thinking content"),
        "a delta for the wrong block kind is rejected before sender assertions"
    );
}

async fn assert_terminal_ordering() {
    let early_done = wiremock_capture(200, done_line("stop")).await;
    assert_eq!(
        early_done.event_types,
        ["error"],
        "done before start does not reach the sender"
    );
    assert_eq!(
        early_done.message.error_message.as_deref(),
        Some("Received done before start"),
        "done before start terminates as an in-band protocol error"
    );

    let direct_error = format!(
        "data: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"setup failed\",\"usage\":{}}}",
        usage_json()
    );
    let direct_error = wiremock_capture(200, direct_error).await;
    assert_eq!(
        direct_error.event_types,
        ["error"],
        "a server error may terminate directly before start"
    );
    assert_eq!(
        direct_error.message.error_message.as_deref(),
        Some("setup failed"),
        "the direct server error is preserved"
    );
}

async fn assert_terminal_and_unknown_events() {
    let terminal_twice = format!(
        "{}\n{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"later\",\"usage\":{}}}\n",
        line(r#"{"type":"start"}"#),
        done_line("stop"),
        usage_json()
    );
    let terminal_twice = wiremock_capture(200, terminal_twice).await;
    assert_eq!(
        terminal_twice.event_types,
        ["start", "done"],
        "only the first terminal frame is emitted"
    );
    assert_eq!(
        terminal_twice.message.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "input after the first terminal frame is ignored"
    );

    let unknown = format!(
        "data: {{\"type\":\"future-event\",\"x\":1}}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        done_line("stop")
    );
    let unknown = wiremock_message(200, unknown).await;
    assert_eq!(
        unknown.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "unknown proxy event tags are ignored"
    );
}

async fn assert_server_error_terminal() {
    let server_error = format!(
        "{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"backend failed\",\"usage\":{},\"providerThinkingLevel\":\"low\"}}",
        line(r#"{"type":"start"}"#),
        usage_json()
    );
    let server_error = wiremock_message(200, server_error).await;
    assert_eq!(
        server_error.error_message.as_deref(),
        Some("backend failed"),
        "the server terminal error message is preserved"
    );
    assert_eq!(
        server_error.usage.input, 3,
        "server terminal usage is preserved"
    );
    assert_eq!(
        server_error.provider_thinking_level.as_deref(),
        Some("low"),
        "server terminal provider thinking level is preserved"
    );
}

async fn assert_http_errors() {
    let refused = wiremock_message(403, String::from(r#"{"error":"permission denied"}"#)).await;
    assert_eq!(
        refused.error_message.as_deref(),
        Some("Proxy error: permission denied"),
        "permission refusal uses the structured proxy error"
    );

    let fallback = wiremock_message(503, String::from("plain failure")).await;
    assert_eq!(
        fallback.error_message.as_deref(),
        Some("Proxy error: 503 Service Unavailable"),
        "an unstructured error body falls back to status and reason"
    );

    let error_prefix = r#"{"error":""#;
    let error_suffix = r#""}"#;
    let filler = MAX_ERROR_BODY_BYTES + 1 - error_prefix.len() - error_suffix.len();
    let beyond_cap = format!("{error_prefix}{}{error_suffix}", "x".repeat(filler));
    let large = wiremock_message(500, beyond_cap).await;
    assert_eq!(
        large.error_message.as_deref(),
        Some("Proxy error: 500 Internal Server Error"),
        "a structured error body beyond the read cap falls back to status and reason"
    );
}

fn padded_unknown_line(extra: usize) -> String {
    let prefix = r#"data: {"type":"future-event","padding":""#;
    let suffix = r#""}"#;
    let filler = MAX_SSE_LINE_BYTES + extra - prefix.len() - suffix.len();
    format!("{prefix}{}{suffix}", "a".repeat(filler))
}

async fn assert_line_cap() {
    let accepted = format!(
        "{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        padded_unknown_line(0),
        done_line("stop")
    );
    assert_eq!(
        padded_unknown_line(0).len(),
        MAX_SSE_LINE_BYTES,
        "test vector is exactly at the cap"
    );
    let accepted = wiremock_message(200, accepted).await;
    assert_eq!(
        accepted.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "a line exactly at 16 MiB is accepted"
    );

    let rejected = format!(
        "{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        padded_unknown_line(1),
        done_line("stop")
    );
    assert_eq!(
        padded_unknown_line(1).len(),
        MAX_SSE_LINE_BYTES + 1,
        "test vector is one byte above the cap"
    );
    let rejected = wiremock_message(200, rejected).await;
    assert!(
        rejected
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("exceeded the 16777216 byte limit")),
        "one byte above 16 MiB terminates in band: {rejected:?}"
    );

    let terminal_then_rejected_body = format!(
        "{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        done_line("stop"),
        padded_unknown_line(1)
    );
    let (url, server) =
        raw_chunked_server_with_close_policy(vec![terminal_then_rejected_body.into_bytes()], true)
            .await;
    let terminal_then_rejected = capture(spawn_proxy_url(&url, SimpleStreamOptions::default()))
        .await
        .message;
    server
        .await
        .unwrap_or_else(|error| panic!("raw server task: {error}"));
    assert_eq!(
        terminal_then_rejected.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "an over-cap line after the first terminal frame is ignored"
    );
}

async fn assert_restart_isolation() {
    let malformed = format!("{}\ndata: {{bad}}\n", line(r#"{"type":"start"}"#));
    let first = wiremock_capture(200, malformed).await;
    assert_eq!(
        first.event_types,
        ["start", "error"],
        "the first invocation ends at its malformed frame"
    );

    let second = wiremock_capture(200, valid_proxy_body()).await;
    assert_eq!(
        second.events[0]["partialContent"],
        json!([]),
        "a fresh invocation starts from an empty partial"
    );
    assert_eq!(
        second.event_types.first(),
        Some(&"start"),
        "the restarted invocation emits its own start"
    );
    assert_eq!(
        second.message.stop_reason,
        ovo_ai::types::content::StopReason::ToolUse,
        "state from a failed invocation does not affect the next one"
    );
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn proxy_stream_matches_pi() {
    assert_exact_request_and_error().await;
    assert_vector_replays().await;
    assert_eof_and_malformed().await;
    assert_invalid_indices().await;
    assert_terminal_ordering().await;
    assert_terminal_and_unknown_events().await;
    assert_server_error_terminal().await;
    assert_http_errors().await;
    assert_line_cap().await;
    assert_restart_isolation().await;
}

async fn assert_option_headers_rejected(headers: serde_json::Value) {
    let server = MockServer::start().await;
    let mut options = SimpleStreamOptions::default();
    options.base.headers = Some(object(&headers));
    let message = capture(spawn_proxy(proxy_options(&server, options)))
        .await
        .message;
    assert_no_request_reaches(&server, message).await;
}

async fn assert_no_request_reaches(server: &MockServer, message: AssistantMessage) {
    assert_eq!(
        message.error_message.as_deref(),
        Some("proxy request headers must not contain credentials"),
        "credential-bearing headers are rejected before dispatch"
    );
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("requests"))
            .is_empty(),
        "a rejected credential-bearing request performs no network I/O"
    );
}

async fn assert_model_header_rejected(header: &str, marker: &str) {
    let server = MockServer::start().await;
    let mut keyed_model = model();
    let mut headers = serde_json::Map::new();
    headers.insert(String::from(header), json!(marker));
    keyed_model.headers = Some(headers);
    let message = capture(spawn_proxy_with_model(
        keyed_model,
        plain_proxy_options(&server),
    ))
    .await
    .message;
    assert_no_request_reaches(&server, message).await;
}

#[tokio::test]
async fn agent_proxy_rejects_credentials_and_insecure_urls() {
    for header in [
        "authorization",
        "proxy-authorization",
        "Cookie",
        "X-Auth-Token",
        "X-ApiKey",
        "X-Api-Key",
        "X-Client-Secret",
    ] {
        let model_marker = format!("generated-model-marker-{header}");
        assert_model_header_rejected(header, &model_marker).await;
        let option_marker = format!("generated-option-marker-{header}");
        assert_option_headers_rejected(json!({header: option_marker})).await;
    }

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .respond_with(ResponseTemplate::new(200).set_body_string(valid_proxy_body()))
        .mount(&server)
        .await;
    let mut options = SimpleStreamOptions::default();
    options.base.headers = Some(object(&json!({"cookie":null,"x-trace":"clean"})));
    let message = capture(spawn_proxy(proxy_options(&server, options)))
        .await
        .message;
    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::ToolUse,
        "null header suppression and ordinary headers remain valid"
    );
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("requests"))
            .len(),
        1,
        "the clean control reaches the proxy exactly once"
    );

    let query_server = MockServer::start().await;
    let query_url = format!("{}/?token=visible", query_server.uri());
    let query_message = capture(spawn_proxy_url(&query_url, SimpleStreamOptions::default()))
        .await
        .message;
    assert_eq!(
        query_message.error_message.as_deref(),
        Some("proxy URL must not contain a query or fragment"),
        "a query-bearing proxy base URL is rejected before dispatch"
    );
    assert!(
        query_server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("requests"))
            .is_empty(),
        "a rejected query-bearing URL performs no network I/O"
    );

    let insecure = capture(spawn_proxy_url(
        "http://example.com",
        SimpleStreamOptions::default(),
    ))
    .await
    .message;
    assert_eq!(
        insecure.error_message.as_deref(),
        Some("proxy URL must use HTTPS except for loopback HTTP"),
        "non-loopback plaintext HTTP is rejected before dispatch"
    );

    let credentialed = capture(spawn_proxy_url(
        "http://user:password@127.0.0.1:9",
        SimpleStreamOptions::default(),
    ))
    .await
    .message;
    assert_eq!(
        credentialed.error_message.as_deref(),
        Some("proxy URL must not contain credentials"),
        "proxy URL userinfo is rejected before dispatch"
    );
}

#[tokio::test]
async fn agent_proxy_rejects_loopback_plaintext_through_forward_proxy() {
    let target = MockServer::start().await;
    let forwarder = MockServer::start().await;
    let mut config = HttpClientConfig::default();
    config.env = Some(object(&json!({"HTTP_PROXY": forwarder.uri()})));
    let message = capture(
        stream_proxy(
            Arc::new(HttpClient::new(config)),
            model(),
            normalize_context(&context()),
            plain_proxy_options(&target),
        )
        .unwrap_or_else(|error| panic!("loopback proxy stream spawns: {error}")),
    )
    .await
    .message;
    assert_eq!(
        message.error_message.as_deref(),
        Some("loopback proxy URL must not be reached through a forward proxy"),
        "the plaintext loopback exception must not route through a forward proxy"
    );
    for server in [forwarder, target] {
        assert!(
            server
                .received_requests()
                .await
                .unwrap_or_else(|| panic!("requests"))
                .is_empty(),
            "neither listener receives the rejected request"
        );
    }
}

#[tokio::test]
async fn agent_proxy_redacts_auth_token_from_errors_and_debug() {
    let marker = generated_marker();
    let terminal = format!(
        "{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"bad {marker}\",\"usage\":{}}}",
        line(r#"{"type":"start"}"#),
        usage_json()
    );
    for (status, body, expected) in [
        (200, terminal, "bad <redacted>"),
        (
            403,
            json!({"error":format!("denied {marker}")}).to_string(),
            "Proxy error: denied <redacted>",
        ),
        (
            500,
            format!("{marker}{}", "x".repeat(MAX_ERROR_BODY_BYTES)),
            "Proxy error: 500 Internal Server Error",
        ),
        (
            200,
            format!("{}\n{}", line(r#"{"type":"start"}"#), done_line(&marker)),
            "Malformed proxy event",
        ),
    ] {
        let (stream, server) = wiremock_stream(status, body, &marker).await;
        let result = capture_marker_free(stream, &marker).await;
        assert_eq!(
            result.message.stop_reason,
            ovo_ai::types::content::StopReason::Error
        );
        assert_eq!(result.message.error_message.as_deref(), Some(expected));
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap_or_else(|| panic!("requests"))
                .len(),
            1
        );
    }

    let server = MockServer::start().await;
    let debug = format!("{:?}", plain_proxy_options(&server));
    assert!(
        !debug.contains("synthetic-proxy-token"),
        "Debug output does not contain the bearer token"
    );
    assert!(
        debug.contains("auth_token: \"<redacted>\""),
        "Debug output marks the bearer token redacted: {debug}"
    );
}

fn assert_marker_free_text(text: &str, marker: &str, label: &str) {
    assert!(
        !text.contains(marker),
        "{label} exposes the proxy bearer marker: {text}"
    );
}

fn assert_marker_free<T: serde::Serialize + std::fmt::Debug>(value: &T, marker: &str, label: &str) {
    let serialized = json!(value).to_string();
    assert_marker_free_text(&serialized, marker, label);
    assert_marker_free_text(&format!("{value:?}"), marker, label);
}

async fn capture_marker_free(mut stream: AssistantStream, marker: &str) -> Capture {
    let mut event_types = Vec::new();
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        assert_marker_free(&event, marker, "stream event");
        assert_marker_free(stream.partial(), marker, "stream partial");
        event_types.push(event_type(&event));
        events.push(event_record(&event, stream.partial()));
    }
    let message = stream.result().await;
    assert_marker_free(&message, marker, "terminal message");
    Capture {
        event_types,
        events,
        message,
    }
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn agent_proxy_redacts_server_controlled_text_and_metadata() {
    let marker = generated_marker();
    assert_redacts_terminal_metadata(&marker).await;
    assert_redacts_split_text_and_signatures(&marker).await;
    assert_redacts_split_json_escapes(&marker).await;
    assert_rejects_numeric_token_echoes().await;
}

async fn assert_redacts_terminal_metadata(marker: &str) {
    let response = format!(
        "{}\n{}\n{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"backend failed\",\"usage\":{},\"providerThinkingLevel\":\"{marker}\"}}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"thinking_start","contentIndex":0}"#),
        line(r#"{"type":"thinking_delta","contentIndex":0,"delta":"thinking"}"#),
        usage_json()
    );
    let (error_stream, error_server) = wiremock_stream(200, response, marker).await;
    let terminal = capture_marker_free(error_stream, marker).await.message;
    assert_eq!(
        error_server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("requests"))
            .len(),
        1,
        "terminal metadata test uses exactly one request"
    );
    assert_eq!(
        terminal.provider_thinking_level.as_deref(),
        Some("<redacted>"),
        "terminal metadata is redacted before exposure"
    );
    assert_eq!(
        json!(terminal.content),
        json!([{"type":"thinking","thinking":"thinking"}]),
        "a clean suffix matching the first bearer byte survives an error mid-block"
    );
    assert_marker_free(&terminal, marker, "terminal metadata");
}

async fn assert_redacts_split_text_and_signatures(marker: &str) {
    for split in 0..=marker.len() {
        let delta_start = json!({
            "type":"text_delta",
            "contentIndex":0,
            "delta":format!("say {}", &marker[..split])
        })
        .to_string();
        let delta_end = json!({
            "type":"text_delta",
            "contentIndex":0,
            "delta":format!("{} now", &marker[split..])
        })
        .to_string();
        let text_end = json!({
            "type":"text_end",
            "contentIndex":0,
            "contentSignature":marker
        })
        .to_string();
        let body = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            line(r#"{"type":"start"}"#),
            line(r#"{"type":"text_start","contentIndex":0}"#),
            line(&delta_start),
            line(&delta_end),
            line(&text_end),
            done_line("stop")
        );
        let (stream, server) = wiremock_stream(200, body, marker).await;
        let capture = capture_marker_free(stream, marker).await;
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap_or_else(|| panic!("requests"))
                .len(),
            1,
            "the redacted successful stream still uses exactly one request"
        );
        assert_eq!(
            json!(capture.message.content),
            json!([{"type":"text","text":"say <redacted> now","textSignature":"<redacted>"}]),
            "split bearer echoes are redacted across streaming text and signatures"
        );
    }
}

async fn assert_redacts_split_json_escapes(marker: &str) {
    let escaped_rest = &marker[1..];
    for (block, delta_kind, end_kind) in [
        ("text_start", "text_delta", "text_end"),
        ("thinking_start", "thinking_delta", "thinking_end"),
    ] {
        let body = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            line(r#"{"type":"start"}"#),
            line(&format!(r#"{{"type":"{block}","contentIndex":0}}"#)),
            line(&json!({"type": delta_kind, "contentIndex": 0, "delta": "pre \\u006"}).to_string()),
            line(
                &json!({"type": delta_kind, "contentIndex": 0, "delta": format!("7{escaped_rest} post")})
                    .to_string()
            ),
            line(&format!(r#"{{"type":"{end_kind}","contentIndex":0}}"#)),
            done_line("stop")
        );
        let (stream, _) = wiremock_stream(200, body, marker).await;
        let capture = capture_marker_free(stream, marker).await;
        let field = if delta_kind == "text_delta" {
            "text"
        } else {
            "thinking"
        };
        assert!(
            capture.message.content[0]
                .as_ref_str_field(field)
                .is_some_and(|text| text.contains("<redacted>")),
            "split JSON escape echo must be redacted for {delta_kind}: {:?}",
            capture.message.content
        );
    }
}

async fn assert_rejects_numeric_token_echoes() {
    let digit_token = "987654321098";
    let start = line(r#"{"type":"start"}"#);
    let tool =
        line(r#"{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"write"}"#);
    for parts in [
        vec![line(
            &json!({"type":"toolcall_delta","contentIndex":0,"delta":format!("{{\"code\":{digit_token}}}")}).to_string(),
        )],
        vec![line(
            &json!({"type":"toolcall_delta","contentIndex":0,"delta":"{\"code\":9.87654321098e11}"}).to_string(),
        )],
        vec![line(
            &json!({"type":"toolcall_end","contentIndex":0,"toolCall":{"type":"toolCall","id":"call-1","name":"write","arguments":{"nested":[987_654_321_098_u64]}}}).to_string(),
        )],
    ] {
        let body = format!("{start}\n{tool}\n{}\n{}", parts.join("\n"), done_line("toolUse"));
        let (stream, _) = wiremock_stream(200, body, digit_token).await;
        let capture = capture_marker_free(stream, digit_token).await;
        assert_eq!(
            capture.message.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "numeric scalar credential echo must be rejected: {parts:?}"
        );
        assert!(
            !capture.event_types.contains(&"toolcall_end"),
            "contaminated numeric tool call must never be exposed"
        );
    }
}

trait ContentTextField {
    fn as_ref_str_field(&self, field: &str) -> Option<&str>;
}

impl ContentTextField for ovo_ai::types::content::AssistantContentBlock {
    fn as_ref_str_field(&self, field: &str) -> Option<&str> {
        match (self, field) {
            (Self::Text(block), "text") => Some(block.text.as_str()),
            (Self::Thinking(block), "thinking") => Some(block.thinking.as_str()),
            _ => None,
        }
    }
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn agent_proxy_clean_delta_boundaries() {
    let marker = "generated-proxy-marker-boundary";

    // Normal thinking block: single "thinking" delta stays intact on block end.
    let body = format!(
        "{}\n{}\n{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"thinking_start","contentIndex":0}"#),
        line(r#"{"type":"thinking_delta","contentIndex":0,"delta":"thinking"}"#),
        line(r#"{"type":"thinking_end","contentIndex":0}"#),
        done_line("stop")
    );
    let (stream, _) = wiremock_stream(200, body, marker).await;
    let capture = capture_marker_free(stream, marker).await;
    let thinking_deltas: Vec<&str> = capture
        .events
        .iter()
        .filter(|event| event["type"] == "thinking_delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(
        thinking_deltas,
        ["thinking"],
        "clean delta matching first token byte must not split into [\"thinkin\", \"g\"]"
    );

    // Normal text block: distinct clean deltas preserve their boundaries.
    let text_body = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":0}"#),
        line(r#"{"type":"text_delta","contentIndex":0,"delta":"thinking"}"#),
        line(r#"{"type":"text_delta","contentIndex":0,"delta":" more"}"#),
        line(r#"{"type":"text_end","contentIndex":0}"#),
        done_line("stop")
    );
    let (text_stream, _) = wiremock_stream(200, text_body, marker).await;
    let text_capture = capture_marker_free(text_stream, marker).await;
    let text_deltas: Vec<&str> = text_capture
        .events
        .iter()
        .filter(|event| event["type"] == "text_delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(
        text_deltas,
        ["thinking", " more"],
        "clean text deltas keep their exact boundaries"
    );

    // Premature EOF after clean "thinking" delta: flush intact before terminal error.
    let eof_body = format!(
        "{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"thinking_start","contentIndex":0}"#),
        line(r#"{"type":"thinking_delta","contentIndex":0,"delta":"thinking"}"#)
    );
    let (eof_stream, _) = wiremock_stream(200, eof_body, marker).await;
    let eof_capture = capture_marker_free(eof_stream, marker).await;
    assert_eq!(
        eof_capture.message.error_message.as_deref(),
        Some(PREMATURE_EOF)
    );
    assert_eq!(
        json!(eof_capture.message.content),
        json!([{"type":"thinking","thinking":"thinking"}]),
        "clean thinking text must survive premature EOF without truncating to \"thinkin\""
    );
    let eof_deltas: Vec<&str> = eof_capture
        .events
        .iter()
        .filter(|event| event["type"] == "thinking_delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(
        eof_deltas,
        ["thinking"],
        "premature EOF emits intact pending clean delta"
    );
}

#[tokio::test]
async fn agent_proxy_rejects_credentials_in_structured_tool_data() {
    let marker = generated_marker();
    let split = marker.len() / 2;
    let delta_start = json!({
        "type":"toolcall_delta",
        "contentIndex":0,
        "delta":format!("{{\"x\":\"{}", &marker[..split])
    })
    .to_string();
    let delta_end = json!({
        "type":"toolcall_delta",
        "contentIndex":0,
        "delta":format!("{}\"}}", &marker[split..])
    })
    .to_string();
    let tool_end = json!({
        "type":"toolcall_end",
        "contentIndex":0,
        "toolCall":{
            "type":"toolCall",
            "id":"call-1",
            "name":"write",
            "arguments":{"x":marker.clone()}
        }
    })
    .to_string();
    let start = line(r#"{"type":"start"}"#);
    let tool =
        line(r#"{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"write"}"#);
    let escaped = json!({
        "type":"toolcall_delta", "contentIndex":0,
        "delta":format!("{{\"x\":\"\\u0067{}", &marker[1..split])
    })
    .to_string();
    for parts in [
        vec![line(&delta_start), line(&delta_end)],
        vec![line(&escaped), line(&delta_end)],
        vec![line(&tool_end)],
    ] {
        let body = format!(
            "{start}\n{tool}\n{}\n{}",
            parts.join("\n"),
            done_line("toolUse")
        );
        let (stream, server) = wiremock_stream(200, body, &marker).await;
        let capture = capture_marker_free(stream, &marker).await;
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap_or_else(|| panic!("requests"))
                .len(),
            1,
            "the contaminated structured stream still uses exactly one request"
        );
        assert_eq!(
            capture.message.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "structured tool data carrying the bearer marker is rejected"
        );
        assert!(
            !capture.event_types.contains(&"toolcall_end"),
            "the contaminated authoritative tool call is never exposed"
        );
        assert!(
            !capture.event_types.contains(&"done"),
            "the contaminated tool call cannot complete successfully"
        );
    }
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn agent_proxy_error_body_must_be_complete() {
    use tokio::io::AsyncWriteExt as _;

    let prefix = r#"{"error":""#;
    let suffix = r#""}"#;
    let exact_len = MAX_ERROR_BODY_BYTES - prefix.len() - suffix.len();
    let exact_msg = "e".repeat(exact_len);
    let exact_body = format!("{prefix}{exact_msg}{suffix}");
    assert_eq!(exact_body.len(), MAX_ERROR_BODY_BYTES);

    // 1. Exact 65,536 B valid JSON error body with confirmed EOF parses JSON.
    let exact = wiremock_message(502, exact_body.clone()).await;
    assert_eq!(
        exact.error_message.as_deref(),
        Some(format!("Proxy error: {exact_msg}").as_str()),
        "exact 65,536-byte complete JSON error body must be parsed"
    );

    // 2. 65,536 B valid JSON followed by 1 trailing byte must NOT trust truncated JSON.
    let trailing_body = format!("{exact_body} ");
    assert_eq!(trailing_body.len(), MAX_ERROR_BODY_BYTES + 1);
    let trailing = wiremock_message(502, trailing_body).await;
    assert_eq!(
        trailing.error_message.as_deref(),
        Some("Proxy error: 502 Bad Gateway"),
        "65,536-byte JSON followed by 1 extra byte must fall back to status and reason"
    );

    // 3. 65,536 B valid JSON held open without EOF must NOT trust unconfirmed body.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind error body server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("error body server addr: {error}"));
    let body_bytes = exact_body.into_bytes();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept: {error}"));
        read_request(&mut socket).await;
        socket
            .write_all(
                b"HTTP/1.1 502 Bad Gateway\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap_or_else(|error| panic!("write head: {error}"));
        write_http_chunk(&mut socket, &body_bytes)
            .await
            .unwrap_or_else(|error| panic!("write body chunk: {error}"));
        // Hold connection open without chunk terminator so EOF is unconfirmed.
        tokio::time::sleep(Duration::from_secs(2)).await;
    });
    let unconfirmed = capture(spawn_proxy_url(
        &format!("http://{address}"),
        SimpleStreamOptions::default(),
    ))
    .await
    .message;
    server.abort();
    assert_eq!(
        unconfirmed.error_message.as_deref(),
        Some("Proxy error: 502 Bad Gateway"),
        "unconfirmed 65,536-byte error body without EOF must fall back to status and reason"
    );
}

#[tokio::test]
async fn agent_proxy_does_not_follow_redirects() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .respond_with(ResponseTemplate::new(302).insert_header("location", "/final"))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/final"))
        .respond_with(ResponseTemplate::new(200).set_body_string(valid_proxy_body()))
        .mount(&server)
        .await;

    let message = capture(spawn_proxy(plain_proxy_options(&server)))
        .await
        .message;
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: 302 Found"),
        "a redirect is terminal instead of being followed"
    );
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("requests"));
    assert_eq!(
        requests.len(),
        1,
        "the redirect does not produce a second proxy request"
    );
    assert_eq!(
        requests[0].url.path(),
        "/api/stream",
        "the only request is the original proxy endpoint"
    );
}

#[tokio::test]
async fn agent_proxy_does_not_retry_retryable_failures() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .respond_with(ResponseTemplate::new(500).set_body_string("plain failure"))
        .mount(&server)
        .await;

    let message = capture(spawn_proxy(plain_proxy_options(&server)))
        .await
        .message;
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: 500 Internal Server Error"),
        "the retryable failure is terminal"
    );
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("requests"))
            .len(),
        1,
        "a retryable status does not produce a second proxy request"
    );
}

#[tokio::test]
async fn agent_proxy_offline_terminates_in_band() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap_or_else(|error| panic!("bind offline probe: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("offline probe address: {error}"));
    drop(listener);
    let capture = capture(spawn_proxy_url(
        &format!("http://{address}"),
        SimpleStreamOptions::default(),
    ))
    .await;
    assert_eq!(
        capture.event_types,
        ["error"],
        "an offline proxy terminates as one in-band error"
    );
    assert!(
        capture
            .message
            .error_message
            .as_deref()
            .is_some_and(|error| !error.is_empty()),
        "the offline error carries transport text"
    );
}

async fn raw_response_server(response: &'static [u8]) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind raw server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("raw server address: {error}"));
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept raw request: {error}"));
        read_request(&mut socket).await;
        socket
            .write_all(response)
            .await
            .unwrap_or_else(|error| panic!("write raw response: {error}"));
    });
    (format!("http://{address}"), task)
}

#[tokio::test]
async fn agent_proxy_header_timeout_terminates_in_band() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind timeout server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("timeout server address: {error}"));
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept timeout request: {error}"));
        read_request(&mut socket).await;
        assert_response_closed(&mut socket).await;
    });
    let mut options = SimpleStreamOptions::default();
    options.base.timeout_ms = Some(100);
    let capture = capture(spawn_proxy_url(&format!("http://{address}"), options)).await;
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .unwrap_or_else(|error| panic!("timeout waiting for close: {error}"))
        .unwrap_or_else(|error| panic!("timeout server task: {error}"));
    assert_eq!(
        capture.event_types,
        ["error"],
        "a header timeout terminates in band"
    );
    assert_eq!(
        capture.message.error_message.as_deref(),
        Some("Request timed out."),
        "the header timeout uses the shared request policy error"
    );
}

#[tokio::test]
async fn agent_proxy_idle_timeout_terminates_in_band() {
    use std::sync::atomic::AtomicBool;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind idle server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("idle server address: {error}"));
    let client_closed = Arc::new(AtomicBool::new(false));
    let server_closed = Arc::clone(&client_closed);
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept idle request: {error}"));
        read_request(&mut socket).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap_or_else(|error| panic!("write idle response head: {error}"));
        let mut incoming = [0_u8; 1];
        tokio::select! {
            _ = socket.read(&mut incoming) => server_closed.store(true, Ordering::SeqCst),
            () = tokio::time::sleep(Duration::from_secs(1)) => {}
        }
        drop(socket);
    });
    let mut config = HttpClientConfig::default();
    config.idle_timeout = Some(Duration::from_millis(20));
    let message = capture(
        stream_proxy(
            Arc::new(HttpClient::new(config)),
            model(),
            normalize_context(&context()),
            proxy_options_for_url(
                format!("http://{address}")
                    .parse()
                    .unwrap_or_else(|error| panic!("idle proxy url: {error}")),
                SimpleStreamOptions::default(),
            ),
        )
        .unwrap_or_else(|error| panic!("idle proxy stream spawns: {error}")),
    )
    .await
    .message;
    server
        .await
        .unwrap_or_else(|error| panic!("idle server task: {error}"));
    assert!(
        message
            .error_message
            .as_deref()
            .is_some_and(|error| !error.is_empty()),
        "an idle response body terminates in band"
    );
    assert!(
        client_closed.load(Ordering::SeqCst),
        "the idle limit closes the response before the server fallback timer"
    );
}

#[tokio::test]
async fn agent_proxy_preserves_custom_status_reason() {
    let (url, server) = raw_response_server(
        b"HTTP/1.1 503 Weird Reason\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )
    .await;
    let message = capture(spawn_proxy_url(&url, SimpleStreamOptions::default()))
        .await
        .message;
    server
        .await
        .unwrap_or_else(|error| panic!("raw server task: {error}"));
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: 503 Weird Reason"),
        "a noncanonical reason phrase is preserved byte-for-byte"
    );
}

fn spawn_proxy_url(url: &str, options: SimpleStreamOptions) -> AssistantStream {
    spawn_proxy(proxy_options_for_url(
        url.parse()
            .unwrap_or_else(|error| panic!("proxy url: {error}")),
        options,
    ))
}

fn request_head_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| index + 4)
}

fn request_content_length(head: &[u8]) -> usize {
    String::from_utf8_lossy(head)
        .split("\r\n")
        .skip(1)
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap_or(0))
        })
        .unwrap_or(0)
}

async fn read_request(socket: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt as _;

    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = socket
            .read(&mut chunk)
            .await
            .unwrap_or_else(|error| panic!("read request: {error}"));
        assert!(read > 0, "client closed before completing its request");
        bytes.extend_from_slice(&chunk[..read]);
        let complete = request_head_end(&bytes)
            .is_some_and(|end| bytes.len() >= end + request_content_length(&bytes[..end]));
        if complete {
            return;
        }
        assert!(
            bytes.len() <= 65_536,
            "test request head or body grew unbounded"
        );
    }
}

async fn write_http_chunk(socket: &mut tokio::net::TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt as _;

    if bytes.is_empty() {
        return Ok(());
    }
    let mut frame = format!("{:x}\r\n", bytes.len()).into_bytes();
    frame.extend_from_slice(bytes);
    frame.extend_from_slice(b"\r\n");
    socket.write_all(&frame).await
}

async fn raw_chunked_server_with_close_policy(
    parts: Vec<Vec<u8>>,
    close_is_expected: bool,
) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind raw server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("raw server address: {error}"));
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|error| panic!("accept raw request: {error}"));
        read_request(&mut socket).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap_or_else(|error| panic!("write response head: {error}"));
        for part in parts {
            match write_http_chunk(&mut socket, &part).await {
                Ok(()) => {}
                Err(error)
                    if close_is_expected
                        && matches!(
                            error.kind(),
                            std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                        ) =>
                {
                    return;
                }
                Err(error) => panic!("write chunk: {error}"),
            }
        }
        match socket.write_all(b"0\r\n\r\n").await {
            Ok(()) => {}
            Err(error)
                if close_is_expected
                    && matches!(
                        error.kind(),
                        std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                    ) => {}
            Err(error) => panic!("write response end: {error}"),
        }
    });
    (format!("http://{address}"), task)
}

async fn raw_chunked_server(parts: Vec<Vec<u8>>) -> (String, tokio::task::JoinHandle<()>) {
    raw_chunked_server_with_close_policy(parts, false).await
}

fn partition_bytes(bytes: &[u8], cuts: &[usize]) -> Vec<Vec<u8>> {
    let mut points = cuts
        .iter()
        .map(|cut| cut % (bytes.len() + 1))
        .collect::<Vec<_>>();
    points.sort_unstable();
    points.dedup();
    let mut parts = Vec::new();
    let mut start = 0;
    for point in points {
        if point > start {
            parts.push(bytes[start..point].to_vec());
            start = point;
        }
    }
    if start < bytes.len() {
        parts.push(bytes[start..].to_vec());
    }
    parts
}

async fn capture_partition(case: &serde_json::Value, cuts: &[usize]) -> Capture {
    let body = case["body"]
        .as_str()
        .unwrap_or_else(|| panic!("vector body"))
        .as_bytes()
        .to_vec();
    let (url, server) = raw_chunked_server(partition_bytes(&body, cuts)).await;
    let capture = capture(spawn_proxy_url(&url, SimpleStreamOptions::default())).await;
    server
        .await
        .unwrap_or_else(|error| panic!("raw server task: {error}"));
    capture
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn agent_proxy_chunk_partitions_match_pi(cuts in prop::collection::vec(any::<usize>(), 0..24)) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("runtime: {error}"));
        runtime.block_on(async {
            for name in ["full-flow", "interleaved-tool-replay"] {
                let case = vector_case(name);
                let capture = capture_partition(&case, &cuts).await;
                assert_matches_vector_case(&capture, &case);
            }
        });
    }
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn agent_proxy_rejects_malformed_event_tags_and_tool_calls() {
    for malformed in [
        "data: null",
        "data: []",
        r#"data: ["start"]"#,
        "data: 1",
        r#"data: "start""#,
        "data: {}",
        r#"data: {"type":0}"#,
        r#"data: {"type":1}"#,
        r#"data: {"type":255}"#,
        &format!(
            r#"data: {{"type":"done","reason":0,"usage":{}}}"#,
            usage_json()
        ),
        &format!(
            r#"data: {{"type":"error","reason":1,"errorMessage":"x","usage":{}}}"#,
            usage_json()
        ),
        r#"data: {"type":"done","reason":"stop","usage":[1,2,3,4,5,[0,0,0,0,0]]}"#,
        r#"data: {"type":"error","reason":"error","errorMessage":"x","usage":{"input":1,"output":1,"cacheRead":0,"cacheWrite":0,"totalTokens":2,"cost":[0,0,0,0,0]}}"#,
    ] {
        let body = format!(
            "{}\n{malformed}\n{}",
            line(r#"{"type":"start"}"#),
            done_line("stop")
        );
        let capture = wiremock_capture(200, body).await;
        assert_eq!(capture.event_types, ["start", "error"], "{malformed}");
        assert_eq!(
            capture.message.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "malformed envelope or terminal event rejected: {malformed}"
        );
    }

    for tool_call in [
        r#"{"id":"call-1","name":"write","arguments":{}}"#,
        r#"{"type":"wrong","id":"call-1","name":"write","arguments":{}}"#,
        r#"{"type":2,"id":"call-1","name":"write","arguments":{}}"#,
        r#"["toolCall","call-1","write",{}]"#,
        r#"{"type":"text","id":"call-1","name":"write","arguments":{},"text":"not-a-call"}"#,
    ] {
        let body = format!(
            "{}\n{}\ndata: {{\"type\":\"toolcall_end\",\"contentIndex\":0,\"toolCall\":{tool_call}}}\n{}",
            line(r#"{"type":"start"}"#),
            line(r#"{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"write"}"#),
            done_line("toolUse")
        );
        let capture = wiremock_capture(200, body).await;
        assert_eq!(
            capture.message.stop_reason,
            ovo_ai::types::content::StopReason::Error,
            "a nested tool call without the exact string discriminator is malformed: {tool_call}"
        );
        assert_eq!(capture.event_types, ["start", "toolcall_start", "error"]);
    }
}

#[tokio::test]
async fn agent_proxy_rejects_done_with_unfinished_tool_calls() {
    let first_end = r#"{"type":"toolcall_end","contentIndex":0,"toolCall":{"type":"toolCall","id":"first","name":"write","arguments":{}}}"#;
    let body = format!(
        "{}\n{}\n{}\n{}\n{}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"toolcall_start","contentIndex":0,"id":"first","toolName":"write"}"#),
        line(r#"{"type":"toolcall_start","contentIndex":1,"id":"second","toolName":"write"}"#),
        line(first_end),
        done_line("toolUse")
    );
    let capture = wiremock_capture(200, body).await;
    assert_eq!(
        capture.message.stop_reason,
        ovo_ai::types::content::StopReason::Error,
        "done cannot complete successfully while any tool call is open"
    );
    assert!(
        capture
            .message
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("toolcall_end") && error.contains("contentIndex 1")),
        "the unfinished interleaved tool call is identified: {:?}",
        capture.message.error_message
    );
    assert_eq!(
        capture.event_types,
        [
            "start",
            "toolcall_start",
            "toolcall_start",
            "toolcall_end",
            "error"
        ]
    );

    let server_error = format!(
        "{}\n{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"backend failed\",\"usage\":{}}}",
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"toolcall_start","contentIndex":0,"id":"open","toolName":"write"}"#),
        usage_json()
    );
    let server_error = wiremock_message(200, server_error).await;
    assert_eq!(
        server_error.error_message.as_deref(),
        Some("backend failed"),
        "server errors may still terminate while a tool call is open"
    );
}

async fn open_exchange(options: SimpleStreamOptions) -> (AssistantStream, tokio::net::TcpStream) {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind raw server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("address: {error}"));
    let stream = spawn_proxy_url(&format!("http://{address}"), options);
    let (mut socket, _) = listener
        .accept()
        .await
        .unwrap_or_else(|error| panic!("accept: {error}"));
    read_request(&mut socket).await;
    socket
        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
        .await
        .unwrap_or_else(|error| panic!("response head: {error}"));
    (stream, socket)
}

async fn assert_response_closed(socket: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt as _;
    match socket.read(&mut [0]).await {
        Ok(0) => {}
        Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => {}
        other => panic!("expected the client to close the response, got {other:?}"),
    }
}

#[tokio::test]
async fn agent_proxy_cancellation_wins_over_backpressured_events() {
    let mut lines = vec![line(r#"{"type":"start"}"#)];
    for index in 0..32 {
        lines.push(line(&format!(
            r#"{{"type":"text_start","contentIndex":{index}}}"#
        )));
        lines.push(line(&format!(
            r#"{{"type":"text_end","contentIndex":{index}}}"#
        )));
    }
    lines.push(done_line("stop"));
    let mut body = lines.join("\n");
    body.push('\n');

    for consumed in [0, 2, 6] {
        tokio::time::timeout(Duration::from_secs(5), async {
            let signal = tokio_util::sync::CancellationToken::new();
            let mut options = SimpleStreamOptions::default();
            options.base.signal = Some(signal.clone());
            let (mut stream, mut socket) = open_exchange(options).await;
            write_http_chunk(&mut socket, body.as_bytes())
                .await
                .unwrap_or_else(|e| panic!("write: {e}"));
            assert!(matches!(
                stream.next().await,
                Some(AssistantMessageEvent::Start)
            ));
            for _ in 0..consumed {
                assert!(matches!(
                    stream.next().await,
                    Some(
                        AssistantMessageEvent::TextStart { .. }
                            | AssistantMessageEvent::TextEnd { .. }
                    )
                ));
            }
            signal.cancel();
            assert_response_closed(&mut socket).await;
            let remaining = capture(stream).await;
            assert_eq!(
                remaining
                    .event_types
                    .iter()
                    .filter(|&&ty| ty == "error")
                    .count(),
                1
            );
            assert!(!remaining.event_types.contains(&"done"));
            assert_eq!(
                remaining.message.stop_reason,
                ovo_ai::types::content::StopReason::Aborted
            );
        })
        .await
        .unwrap_or_else(|error| panic!("backpressure cancellation test timed out: {error}"));
    }
}

#[tokio::test]
async fn agent_proxy_enforces_aggregate_response_budget() {
    const LIMIT: usize = 32 * 1024 * 1024;
    let heartbeat = format!(":{}\n", "x".repeat(65_534));
    let done = done_line("stop");
    for (size, suffix, expected) in [
        (LIMIT, "", "done"),
        (LIMIT + 1, "", "error"),
        (LIMIT + 1, "\n!", "done"),
    ] {
        let mut body = format!("{}\n", line(r#"{"type":"start"}"#));
        let padding = size - body.len() - done.len() - suffix.len() - 1;
        body.push_str(&heartbeat.repeat(padding / heartbeat.len()));
        body.push_str(&"x".repeat(padding % heartbeat.len()));
        body.push('\n');
        body.push_str(&done);
        body.push_str(suffix);
        assert_eq!(body.len(), size);
        for cuts in [&[][..], &[1, LIMIT - 2, LIMIT - 1, LIMIT]] {
            let parts = partition_bytes(body.as_bytes(), cuts);
            let (url, server) = raw_chunked_server_with_close_policy(parts, true).await;
            let capture = capture(spawn_proxy_url(&url, SimpleStreamOptions::default())).await;
            server
                .await
                .unwrap_or_else(|error| panic!("server: {error}"));
            assert_eq!(capture.event_types, ["start", expected]);
            if expected == "error" {
                assert_eq!(
                    capture.message.error_message.as_deref(),
                    Some("proxy response exceeded the 33554432 byte limit")
                );
            }
        }
    }
}

#[tokio::test]
async fn agent_proxy_cancellation_mid_tool_aborts() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let signal = tokio_util::sync::CancellationToken::new();
        let mut options = SimpleStreamOptions::default();
        options.base.signal = Some(signal.clone());
        let (mut stream, mut socket) = open_exchange(options).await;
        let open_tool = format!(
            "{}\n{}\n{}\n",
            line(r#"{"type":"start"}"#),
            line(r#"{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"write"}"#),
            line(r#"{"type":"toolcall_delta","contentIndex":0,"delta":"{\"path\":"}"#)
        );
        write_http_chunk(&mut socket, open_tool.as_bytes())
            .await
            .unwrap_or_else(|error| panic!("write open tool chunk: {error}"));

        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Start)
        ));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::ToolcallStart { .. })
        ));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::ToolcallDelta { .. })
        ));
        signal.cancel();
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Error {
                reason: ovo_ai::stream::ErrorReason::Aborted,
                ..
            })
        ));
        assert!(
            stream.next().await.is_none(),
            "the aborted terminal event completes the stream"
        );
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            ovo_ai::types::content::StopReason::Aborted,
            "cancellation while a tool call is open aborts the result"
        );
        assert_eq!(
            message.error_message.as_deref(),
            Some("Request aborted by user"),
            "cancellation uses pi's abort text"
        );
    })
    .await
    .unwrap_or_else(|error| panic!("cancellation test timed out: {error}"));
}

#[tokio::test]
async fn agent_proxy_drop_cancels_io() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (stream, mut socket) = open_exchange(SimpleStreamOptions::default()).await;
        drop(stream);
        assert_response_closed(&mut socket).await;
    })
    .await
    .unwrap_or_else(|error| panic!("drop test timed out: {error}"));
}
