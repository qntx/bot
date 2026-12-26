//! `AGENT-PROXY` — proxy transport request, event reconstruction and failure behavior.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use ovo_ai::agent_proxy::{ProxyStreamOptions, stream_proxy};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::http::sse::MAX_SSE_LINE_BYTES;
use ovo_ai::options::{CacheRetention, SimpleStreamOptions, Transport};
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_ai::types::tool::ToolChoice;
use proptest::prelude::*;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PREMATURE_EOF: &str = "Connection closed by proxy server before the response completed";

fn model() -> Model {
    serde_json::from_value(json!({
        "id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"https://provider.invalid",
        "input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
        "reasoning":false,"contextWindow":128_000,"maxTokens":16_384
    }))
    .unwrap_or_else(|error| panic!("model: {error}"))
}

fn context() -> Context {
    serde_json::from_value(json!({
        "messages":[{"role":"user","content":"hi","timestamp":1}]
    }))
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
        auth_token: secrecy::SecretString::from(String::from("proxy-token")),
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

fn usage_json() -> &'static str {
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
    [
        line(r#"{"type":"start"}"#),
        line(r#"{"type":"text_start","contentIndex":0}"#),
        line(r#"{"type":"text_delta","contentIndex":0,"delta":"Hel"}"#),
        line(r#"{"type":"text_delta","contentIndex":0,"delta":"lo"}"#),
        line(r#"{"type":"text_end","contentIndex":0,"contentSignature":"text-signature"}"#),
        line(r#"{"type":"thinking_start","contentIndex":1}"#),
        line(r#"{"type":"thinking_delta","contentIndex":1,"delta":"think"}"#),
        line(r#"{"type":"thinking_end","contentIndex":1,"contentSignature":"thinking-signature"}"#),
        line(r#"{"type":"toolcall_start","contentIndex":2,"id":"call-1","toolName":"write"}"#),
        line(r#"{"type":"toolcall_delta","contentIndex":2,"delta":"{\"path\":\"a.ts\",\"content\":\"partial\"}"}"#),
        line(r#"{"type":"toolcall_end","contentIndex":2,"toolCall":{"type":"toolCall","id":"call-1","name":"write","arguments":{"path":"a.ts","content":"final"},"namespace":"dynamic_tools"}}"#),
        done_line("toolUse"),
    ]
    .join("\n\n")
}

fn event_type(event: &AssistantMessageEvent) -> &'static str {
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
    partials: Vec<serde_json::Value>,
    message: AssistantMessage,
}

async fn capture(mut stream: AssistantStream) -> Capture {
    let mut event_types = Vec::new();
    let mut partials = Vec::new();
    while let Some(event) = stream.next().await {
        event_types.push(event_type(&event));
        partials.push(json!(stream.partial().content));
    }
    Capture {
        event_types,
        partials,
        message: stream.result().await,
    }
}

fn spawn_proxy(options: ProxyStreamOptions) -> AssistantStream {
    stream_proxy(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        model(),
        normalize_context(&context()),
        options,
    )
    .unwrap_or_else(|error| panic!("proxy stream spawns: {error}"))
}

async fn wiremock_capture(status: u16, body: String) -> Capture {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .respond_with(ResponseTemplate::new(status).set_body_string(body))
        .mount(&server)
        .await;
    capture(spawn_proxy(plain_proxy_options(&server))).await
}

async fn wiremock_message(status: u16, body: String) -> AssistantMessage {
    wiremock_capture(status, body).await.message
}

async fn assert_exact_request_and_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .and(header("authorization", "Bearer proxy-token"))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(401).set_body_string(r#"{"error":"denied"}"#))
        .mount(&server)
        .await;

    let message = capture(spawn_proxy(full_proxy_options(&server)))
        .await
        .message;

    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: denied")
    );
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("requests"));
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].body,
        concat!(
            r#"{"model":{"id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"https://provider.invalid","input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},"reasoning":false,"contextWindow":128000,"maxTokens":16384},"context":{"messages":[{"role":"user","content":"hi","timestamp":1}]},"options":{"#,
            r#""temperature":0.25,"samplingParams":{"top_p":0.5,"nested":{"keep":true}},"maxTokens":321,"reasoning":"high","cacheRetention":"long","sessionId":"session-1","disableContinuation":true,"headers":{"x-trace":"abc","x-null":null},"metadata":{"trace":"meta"},"transport":"websocket-cached","thinkingBudgets":{"minimal":11,"low":22,"medium":33,"high":44},"maxRetryDelayMs":1234}}"#,
        )
        .as_bytes()
    );
}

fn assert_success_capture(capture: &Capture) {
    assert_eq!(
        capture.event_types,
        [
            "start",
            "text_start",
            "text_delta",
            "text_delta",
            "text_end",
            "thinking_start",
            "thinking_delta",
            "thinking_end",
            "toolcall_start",
            "toolcall_delta",
            "toolcall_end",
            "done",
        ]
    );
    assert_eq!(capture.partials[2], json!([{"type":"text","text":"Hel"}]));
    assert_eq!(capture.partials[3], json!([{"type":"text","text":"Hello"}]));
    assert_eq!(
        capture.message.stop_reason,
        ovo_ai::types::content::StopReason::ToolUse
    );
    assert_eq!(capture.message.usage.input, 3);
    assert_eq!(
        capture.message.provider_thinking_level.as_deref(),
        Some("high")
    );
    assert_eq!(
        json!(capture.message.content),
        json!([
            {"type":"text","text":"Hello","textSignature":"text-signature"},
            {"type":"thinking","thinking":"think","thinkingSignature":"thinking-signature"},
            {"type":"toolCall","id":"call-1","name":"write","arguments":{"path":"a.ts","content":"final"},"namespace":"dynamic_tools"},
        ])
    );
}

async fn assert_success_replay() {
    let capture = wiremock_capture(200, valid_proxy_body()).await;
    assert_success_capture(&capture);
}

async fn assert_error_cases() {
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
        ovo_ai::types::content::StopReason::Error
    );
    assert!(
        malformed
            .error_message
            .as_deref()
            .is_some_and(|e| !e.is_empty()),
        "malformed frame terminates in band"
    );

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
        Some("Received thinking_delta for non-thinking content")
    );

    let terminal_twice = format!(
        "{}\n{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"later\",\"usage\":{}}}\n",
        line(r#"{"type":"start"}"#),
        done_line("stop"),
        usage_json()
    );
    let terminal_twice = wiremock_capture(200, terminal_twice).await;
    assert_eq!(terminal_twice.event_types, ["start", "done"]);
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

    let server_error = format!(
        "{}\ndata: {{\"type\":\"error\",\"reason\":\"error\",\"errorMessage\":\"backend failed\",\"usage\":{},\"providerThinkingLevel\":\"low\"}}",
        line(r#"{"type":"start"}"#),
        usage_json()
    );
    let server_error = wiremock_message(200, server_error).await;
    assert_eq!(
        server_error.error_message.as_deref(),
        Some("backend failed")
    );
    assert_eq!(server_error.usage.input, 3);
    assert_eq!(server_error.provider_thinking_level.as_deref(), Some("low"));
}

async fn assert_http_errors() {
    let refused = wiremock_message(403, String::from(r#"{"error":"permission denied"}"#)).await;
    assert_eq!(
        refused.error_message.as_deref(),
        Some("Proxy error: permission denied")
    );

    let fallback = wiremock_message(503, String::from("plain failure")).await;
    assert_eq!(
        fallback.error_message.as_deref(),
        Some("Proxy error: 503 Service Unavailable")
    );

    let large = wiremock_message(500, " ".repeat(70_000)).await;
    assert_eq!(
        large.error_message.as_deref(),
        Some("Proxy error: 500 Internal Server Error"),
        "an error body beyond the read cap falls back to status and reason"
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
}

async fn assert_restart_isolation() {
    let malformed = format!("{}\ndata: {{bad}}\n", line(r#"{"type":"start"}"#));
    let first = wiremock_capture(200, malformed).await;
    assert_eq!(first.event_types, ["start", "error"]);

    let second = wiremock_capture(200, valid_proxy_body()).await;
    assert_eq!(
        second.partials[0],
        json!([]),
        "a fresh invocation starts from an empty partial"
    );
    assert_eq!(second.event_types.first(), Some(&"start"));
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
    assert_success_replay().await;
    assert_error_cases().await;
    assert_http_errors().await;
    assert_line_cap().await;
    assert_restart_isolation().await;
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

async fn write_http_chunk(socket: &mut tokio::net::TcpStream, bytes: &[u8]) {
    use tokio::io::AsyncWriteExt as _;

    if bytes.is_empty() {
        return;
    }
    socket
        .write_all(format!("{:x}\r\n", bytes.len()).as_bytes())
        .await
        .unwrap_or_else(|error| panic!("write chunk size: {error}"));
    socket
        .write_all(bytes)
        .await
        .unwrap_or_else(|error| panic!("write chunk: {error}"));
    socket
        .write_all(b"\r\n")
        .await
        .unwrap_or_else(|error| panic!("write chunk end: {error}"));
}

async fn raw_chunked_server(parts: Vec<Vec<u8>>) -> (String, tokio::task::JoinHandle<()>) {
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
            write_http_chunk(&mut socket, &part).await;
        }
        socket
            .write_all(b"0\r\n\r\n")
            .await
            .unwrap_or_else(|error| panic!("write response end: {error}"));
    });
    (format!("http://{address}"), task)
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

async fn capture_partition(cuts: &[usize]) -> Capture {
    let body = valid_proxy_body().into_bytes();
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
            let capture = capture_partition(&cuts).await;
            assert_success_capture(&capture);
        });
    }
}

#[tokio::test]
async fn agent_proxy_cancellation_mid_tool_aborts() {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind raw server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("raw server address: {error}"));
    let signal = tokio_util::sync::CancellationToken::new();
    let mut options = SimpleStreamOptions::default();
    options.base.signal = Some(signal.clone());
    let mut stream = spawn_proxy_url(&format!("http://{address}"), options);

    tokio::time::timeout(Duration::from_secs(5), async {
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
        let open_tool = format!(
            "{}\n{}\n{}\n",
            line(r#"{"type":"start"}"#),
            line(r#"{"type":"toolcall_start","contentIndex":0,"id":"call-1","toolName":"write"}"#),
            line(r#"{"type":"toolcall_delta","contentIndex":0,"delta":"{\"path\":"}"#)
        );
        write_http_chunk(&mut socket, open_tool.as_bytes()).await;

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
        assert!(stream.next().await.is_none());
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            ovo_ai::types::content::StopReason::Aborted
        );
        assert_eq!(
            message.error_message.as_deref(),
            Some("Request aborted by user")
        );
    })
    .await
    .unwrap_or_else(|error| panic!("cancellation test timed out: {error}"));
}

#[tokio::test]
async fn agent_proxy_drop_cancels_io() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind raw server: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("raw server address: {error}"));
    let stream = spawn_proxy_url(&format!("http://{address}"), SimpleStreamOptions::default());

    tokio::time::timeout(Duration::from_secs(5), async {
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
        drop(stream);
        let mut byte = [0_u8; 1];
        let closed = match socket.read(&mut byte).await {
            Ok(0) | Err(_) => true,
            Ok(_) => false,
        };
        assert!(closed, "dropping the stream closes the in-flight response");
    })
    .await
    .unwrap_or_else(|error| panic!("drop test timed out: {error}"));
}
