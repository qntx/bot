//! parity: AI-PROVIDERS-ALL
//! parity: AI-API-GOOGLE-ULTRA
//!
//! `AI-PROVIDERS-ALL` — Google Interactions request and stream parity
//! against the upstream dist, including terminal-status mapping.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::google_interactions::{
    GoogleInteractionsApi, GoogleInteractionsOptions, InteractionsToolChoice,
};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::http::error_body::{MAX_PROVIDER_ERROR_BODY_CHARS, truncate_error_text};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::{AssistantContentBlock, StopReason};
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector, vector_cases};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::Notify;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::raw_http::read_request;

const COMPLETED_SSE: &str = concat!(
    "event: step.start\n",
    "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n",
    "event: step.delta\n",
    "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"answer\"}}\n\n",
    "event: step.stop\n",
    "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
    "event: interaction.completed\n",
    "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\"}}\n\n"
);

fn stream_options(case: &Value) -> StreamOptions {
    let options = &case["options"];
    let mut value = StreamOptions::default();
    value.temperature = options["temperature"].as_f64();
    value.max_tokens = options["maxTokens"].as_u64();
    value.headers = options["headers"].as_object().cloned();
    value.identity = options
        .get("identity")
        .map(|identity| serde_json::from_value(identity.clone()))
        .transpose()
        .unwrap_or_else(|e| panic!("identity: {e}"));
    value.timeout_ms = options["timeoutMs"].as_u64();
    value.max_retries = options["maxRetries"]
        .as_u64()
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX));
    value.max_retry_delay_ms = options["maxRetryDelayMs"].as_f64();
    if case["payloadUndefined"].as_bool() == Some(true) {
        value.on_payload = Some(Arc::new(|_params, _model| {
            Box::pin(async move { Ok(None) })
        }));
    } else if case["payloadNull"].as_bool() == Some(true) {
        value.on_payload = Some(Arc::new(|_params, _model| {
            Box::pin(async move { Ok(Some(Value::Null)) })
        }));
    } else if let Some(patch) = case.get("payloadPatch").filter(|patch| patch.is_object()) {
        let delete: Vec<String> = patch["delete"]
            .as_array()
            .unwrap_or(&Vec::new())
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let set = patch["set"].as_object().cloned().unwrap_or_default();
        value.on_payload = Some(Arc::new(move |params, _model| {
            let delete = delete.clone();
            let set = set.clone();
            let mut object = params.as_object().cloned().unwrap_or_default();
            Box::pin(async move {
                for key in &delete {
                    object.shift_remove(key);
                }
                for (key, entry) in &set {
                    object.insert(key.clone(), entry.clone());
                }
                Ok(Some(Value::Object(object)))
            })
        }));
    }
    value
}

fn interactions_options(case: &Value) -> GoogleInteractionsOptions {
    let mut value = GoogleInteractionsOptions::default();
    value.base = stream_options(case);
    value.thinking_level = serde_json::from_value(case["options"]["thinkingLevel"].clone())
        .unwrap_or_else(|e| panic!("thinking level: {e}"));
    value.tool_choice = case["options"]["toolChoice"]
        .as_str()
        .and_then(|choice| match choice {
            "auto" => Some(InteractionsToolChoice::Auto),
            "none" => Some(InteractionsToolChoice::None),
            "any" => Some(InteractionsToolChoice::Any),
            _ => None,
        });
    value
}

fn simple_options(case: &Value) -> SimpleStreamOptions {
    let mut value = SimpleStreamOptions::default();
    value.base = stream_options(case);
    value.reasoning = case["options"]
        .get("reasoning")
        .and_then(|level| serde_json::from_value(level.clone()).ok());
    value.tool_choice = case["options"]
        .get("toolChoice")
        .and_then(|choice| serde_json::from_value(choice.clone()).ok());
    value
}

async fn serve_completed() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(COMPLETED_SSE, "text/event-stream"))
        .mount(&server)
        .await;
    server
}

/// Replay one generated request vector through the public stream API and
/// compare the exact bytes a local server receives.
async fn check_request_case(case: &Value) {
    let name = case["name"].as_str().unwrap_or("?");
    let server = serve_completed().await;
    let mut model: Model = serde_json::from_value(case["model"].clone())
        .unwrap_or_else(|e| panic!("{name}: model: {e}"));
    let suffix = if name == "custom-base-url-trailing-slashes" {
        "/v1beta////"
    } else {
        "/v1beta"
    };
    model.base_url = format!("{}{suffix}", server.uri());
    let context: Context = serde_json::from_value(case["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    let transcript = normalize_context(&context);
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleInteractionsApi::new(http);
    let stream = if case["simple"].as_bool() == Some(true) {
        api.stream_simple(&model, transcript, simple_options(case))
    } else {
        api.stream_with(&model, transcript, interactions_options(case))
    };
    let message = stream.result().await;
    let requests = server.received_requests().await.unwrap_or_default();
    if let Some(expected_error) = case["request"]["error"].as_str() {
        assert!(
            requests.is_empty(),
            "{name}: dispatched without credentials"
        );
        assert_eq!(
            message.error_message.as_deref(),
            Some(expected_error),
            "{name}: credential error"
        );
        return;
    }
    assert_eq!(requests.len(), 1, "{name}: request count");
    let request = &requests[0];
    let expected_url = reqwest::Url::parse(case["request"]["url"].as_str().unwrap_or_default())
        .unwrap_or_else(|e| panic!("{name}: expected url: {e}"));
    assert_eq!(request.method.as_str(), "POST", "{name}: method");
    assert_eq!(request.url.path(), expected_url.path(), "{name}: path");
    let expected_body = case["request"]["body"].as_str().unwrap_or_default();
    assert_eq!(
        String::from_utf8_lossy(&request.body),
        expected_body,
        "{name}: body\n  got: {}\n  want: {expected_body}",
        String::from_utf8_lossy(&request.body)
    );

    let expected_headers = case["request"]["headers"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    for (key, expected) in &expected_headers {
        let actual = request
            .headers
            .get(key.to_ascii_lowercase().as_str())
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(
            actual,
            expected.as_str().unwrap_or_default(),
            "{name}: header {key}"
        );
    }
    let mut expected_names: Vec<String> = expected_headers
        .keys()
        .map(|key| key.to_ascii_lowercase())
        .collect();
    expected_names.sort();
    let transport_accept = !expected_names.iter().any(|key| key == "accept")
        && request
            .headers
            .get("accept")
            .and_then(|value| value.to_str().ok())
            == Some("*/*");
    let mut actual_names: Vec<String> = request
        .headers
        .keys()
        .map(|key| key.as_str().to_owned())
        .filter(|key| {
            !(matches!(key.as_str(), "host" | "content-length" | "connection")
                || (transport_accept && key == "accept"))
        })
        .collect();
    actual_names.sort();
    assert_eq!(
        actual_names, expected_names,
        "{name}: exact adapter header set"
    );
}

/// An event as the generator records it: terminal events keep type and reason.
fn recorded(
    event: &AssistantMessageEvent,
    partial: &ovo_ai::types::message::AssistantMessage,
) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            serde_json::json!({ "type": value["type"], "reason": value["reason"] })
        }
        AssistantMessageEvent::ToolcallStart { .. }
        | AssistantMessageEvent::ThinkingStart { .. }
        | AssistantMessageEvent::ThinkingDelta { .. }
        | AssistantMessageEvent::ThinkingEnd { .. } => {
            let mut partial: Value =
                ovo_ai::json::to_string(&Message::Assistant(Box::new(partial.clone())))
                    .and_then(|text| ovo_ai::json::from_str(&text))
                    .unwrap_or_else(|e| panic!("partial: {e}"));
            if let Some(object) = partial.as_object_mut() {
                object.shift_remove("timestamp");
            }
            if let Some(object) = value.as_object_mut() {
                object.insert(String::from("partial"), partial);
            }
            value
        }
        _ => value,
    }
}

fn engine_error_text(text: &str) -> bool {
    text.contains("is not valid JSON")
        || text.contains("in JSON at position")
        || text.starts_with("Expected property name")
        || text.starts_with("Unexpected token")
        || text.starts_with("Expected ','")
        || (text.starts_with("expected ") && text.contains(" line ") && text.contains(" column "))
        || (text.contains(" at line ") && text.contains(" column "))
}

/// `engine-error-text`: V8 and `serde_json` phrase JSON syntax failures
/// differently; mask only strings carrying those engine details.
fn mask_engine_errors(value: &Value) -> Value {
    match value {
        Value::Array(entries) => Value::Array(entries.iter().map(mask_engine_errors).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, entry)| (key.clone(), mask_engine_errors(entry)))
                .collect(),
        ),
        Value::String(text) if engine_error_text(text) => Value::from("<engine-error-text>"),
        other => other.clone(),
    }
}

fn decode_hex(hex: &str) -> Vec<u8> {
    let bytes = hex.as_bytes();
    assert_eq!(bytes.len() % 2, 0, "odd hex length");
    bytes
        .chunks(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair).unwrap_or_default();
            u8::from_str_radix(text, 16).unwrap_or_else(|e| panic!("hex {text}: {e}"))
        })
        .collect()
}

const fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        _ => "Status",
    }
}

async fn write_scripted_response(socket: &mut tokio::net::TcpStream, script: &Value) {
    let status = u16::try_from(script["status"].as_u64().unwrap_or(500)).unwrap_or(500);
    let mut head = format!("HTTP/1.1 {status} {}\r\n", reason_phrase(status));
    if let Some(headers) = script["headers"].as_object() {
        for (name, value) in headers {
            let entries = value
                .as_array()
                .map_or_else(|| std::slice::from_ref(value), Vec::as_slice);
            for entry in entries {
                let text = entry
                    .as_str()
                    .unwrap_or_else(|| panic!("invalid scripted {name}"));
                write!(head, "{name}: {text}\r\n").unwrap_or_else(|e| panic!("header write: {e}"));
            }
        }
    }
    if script["nullBody"].as_bool() == Some(true) {
        head.push_str("\r\n");
        socket.write_all(head.as_bytes()).await.unwrap_or_default();
        return;
    }
    head.push_str("connection: close\r\ntransfer-encoding: chunked\r\n\r\n");
    socket.write_all(head.as_bytes()).await.unwrap_or_default();
    if let Some(chunks) = script["chunks"].as_array() {
        for chunk in chunks {
            let bytes = decode_hex(chunk.as_str().unwrap_or_default());
            socket
                .write_all(format!("{:x}\r\n", bytes.len()).as_bytes())
                .await
                .unwrap_or_default();
            socket.write_all(&bytes).await.unwrap_or_default();
            socket.write_all(b"\r\n").await.unwrap_or_default();
            socket.flush().await.unwrap_or_default();
            tokio::task::yield_now().await;
        }
    }
    socket.write_all(b"0\r\n\r\n").await.unwrap_or_default();
    socket.flush().await.unwrap_or_default();
}

/// Serve the case's response sequence over raw TCP. HTTP chunk boundaries
/// reproduce the generator's `ReadableStream` enqueue boundaries, including
/// splits inside SSE frames and UTF-8 sequences.
async fn serve_stream_case(
    case: &Value,
) -> (
    String,
    Arc<AtomicUsize>,
    tokio_util::task::AbortOnDropHandle<()>,
) {
    let scripts = case["responses"].as_array().cloned().unwrap_or_default();
    assert!(!scripts.is_empty(), "stream case has no responses");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind stream server: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("stream server address: {e}"));
    let calls = Arc::new(AtomicUsize::new(0));
    let counting = Arc::clone(&calls);
    let task = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let index = counting.fetch_add(1, Ordering::SeqCst);
            let script = &scripts[index.min(scripts.len() - 1)];
            read_request(&mut socket).await;
            write_scripted_response(&mut socket, script).await;
        }
    });
    (
        format!("http://{address}"),
        calls,
        tokio_util::task::AbortOnDropHandle::new(task),
    )
}

type SharedStatusList = Arc<Mutex<Vec<u16>>>;
type SharedValueList = Arc<Mutex<Vec<Value>>>;

/// Install the vector replay observers. The response hook also reproduces
/// cases whose upstream abort signal fires as soon as the first response is
/// visible to user code.
fn install_stream_observers(
    options: &mut GoogleInteractionsOptions,
    signal: &tokio_util::sync::CancellationToken,
    abort_on_response: bool,
) -> (SharedStatusList, SharedValueList) {
    let response_statuses = Arc::new(Mutex::new(Vec::<u16>::new()));
    {
        let captured = Arc::clone(&response_statuses);
        let signal = signal.clone();
        options.base.on_response = Some(Arc::new(move |metadata, _model| {
            let captured = Arc::clone(&captured);
            let signal = signal.clone();
            let status = metadata.status;
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(status);
                if abort_on_response {
                    signal.cancel();
                }
            })
        }));
    }
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&provider_events);
        options.base.on_provider_stream_event = Some(Arc::new(move |data, _model| {
            let captured = Arc::clone(&captured);
            let data = data.clone();
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(data);
            })
        }));
    }
    (response_statuses, provider_events)
}

static STREAMS: LazyLock<Value> =
    LazyLock::new(|| vector("vectors/ai/google-interactions-stream.json"));

/// Replay one generated stream vector and compare events, raw provider
/// events, response-hook statuses, call count and the final message.
async fn check_stream_case(case: &Value) {
    let name = case["name"].as_str().unwrap_or("?");
    let vectors = &*STREAMS;
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    let (base_url, calls, _server) = serve_stream_case(case).await;
    let mut model: Model = serde_json::from_value(vectors["model"].clone())
        .unwrap_or_else(|e| panic!("{name}: model: {e}"));
    model.base_url = base_url;
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let api = GoogleInteractionsApi::new(http);
    let mut options = GoogleInteractionsOptions::default();
    options.base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": "Bearer interactions-test-token"
    }))
    .ok();
    options.base.identity = serde_json::from_value(serde_json::json!({
        "userAgent": { "custom": "parity-agent/1.0" }
    }))
    .ok();
    options.base.max_retries = case["maxRetries"]
        .as_u64()
        .map_or(Some(0), |v| u32::try_from(v).ok());
    options.base.max_retry_delay_ms = case["maxRetryDelayMs"].as_f64();
    let signal = tokio_util::sync::CancellationToken::new();
    options.base.signal = Some(signal.clone());
    if case["abort"].as_str() == Some("before") {
        signal.cancel();
    }
    let (response_statuses, provider_events) = install_stream_observers(
        &mut options,
        &signal,
        case["abort"].as_str() == Some("on-first-response"),
    );
    let mut stream = api.stream_with(&model, normalize_context(&context), options);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(recorded(&event, stream.partial()));
    }
    let message = Message::Assistant(Box::new(stream.result().await));
    let mut message: Value = ovo_ai::json::to_string(&message)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("{name}: message serialization: {e}"));
    if let Some(object) = message.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
    }

    assert_eq!(
        calls.load(Ordering::SeqCst),
        case["calls"].as_u64().unwrap_or_default() as usize,
        "{name}: call count"
    );
    let response_statuses = response_statuses
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let response_statuses = Value::Array(
        response_statuses
            .iter()
            .map(|status| Value::from(*status))
            .collect(),
    );
    assert!(
        js_value_eq(&response_statuses, &case["responseStatuses"]),
        "{name}: response statuses\n  got:  {response_statuses}\n  want: {}",
        case["responseStatuses"]
    );
    let events = mask_engine_errors(&Value::Array(events));
    assert!(
        js_value_eq(&events, &mask_engine_errors(&case["events"])),
        "{name}: events\n  got:  {events}\n  want: {}",
        case["events"]
    );
    let provider_events = {
        let captured = provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Value::Array(captured.clone())
    };
    assert!(
        js_value_eq(&provider_events, &case["providerEvents"]),
        "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
        case["providerEvents"]
    );
    let message = mask_invalid_raw_stop_reason(&mask_engine_errors(&message));
    let expected_message = mask_bounded_provider_display(
        &mask_invalid_raw_stop_reason(&mask_engine_errors(&case["message"])),
        case,
    );
    assert!(
        js_value_eq(&message, &expected_message),
        "{name}: message\n  got:  {message}\n  want: {expected_message}"
    );
}

/// The upstream oracle keeps a long provider error string whole. The port
/// intentionally publishes only the shared bounded rendering while still
/// classifying the complete scanned text; vectors carrying `displayCapText`
/// identify the exact upstream substring subject to that display bound.
fn mask_bounded_provider_display(value: &Value, case: &Value) -> Value {
    let Some(cap_text) = case["displayCapText"].as_str() else {
        return value.clone();
    };
    let mut masked = value.clone();
    let Some(error) = masked["errorMessage"].as_str() else {
        return masked;
    };
    let bounded = truncate_error_text(cap_text, MAX_PROVIDER_ERROR_BODY_CHARS);
    masked["errorMessage"] = Value::String(error.replacen(cap_text, &bounded, 1));
    masked
}

/// A malformed non-string terminal status is outside the canonical
/// `rawStopReason: string` schema. The adapter still preserves its exact
/// in-band terminal error, but the untypeable raw metadata value itself is
/// not represented in the Rust message model.
fn mask_invalid_raw_stop_reason(value: &Value) -> Value {
    let mut masked = value.clone();
    if let Some(object) = masked.as_object_mut()
        && object
            .get("rawStopReason")
            .is_some_and(|reason| !reason.is_string())
    {
        object.shift_remove("rawStopReason");
    }
    masked
}

fn stream_case(name: &str) -> Value {
    STREAMS["cases"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|case| case["name"].as_str() == Some(name))
        .cloned()
        .unwrap_or_else(|| panic!("missing stream case {name}"))
}

async fn run_wiremock_once(
    status: u16,
    body: &str,
    timeout_ms: Option<u64>,
    delay: Option<Duration>,
) -> (
    ovo_ai::types::message::AssistantMessage,
    Vec<wiremock::Request>,
) {
    let server = MockServer::start().await;
    let mut response = ResponseTemplate::new(status).set_body_raw(body, "text/event-stream");
    if let Some(delay) = delay {
        response = response.set_delay(delay);
    }
    Mock::given(method("POST"))
        .respond_with(response)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let mut options = token_options("interactions-test-token");
    options.base.timeout_ms = timeout_ms;
    let message = api
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    let requests = server.received_requests().await.unwrap_or_default();
    (message, requests)
}

fn fixture(base_url: String) -> (Model, Context) {
    let vectors = &*STREAMS;
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = base_url;
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    (model, context)
}

fn new_api() -> GoogleInteractionsApi {
    GoogleInteractionsApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())))
}

fn token_options(token: &str) -> GoogleInteractionsOptions {
    let mut options = GoogleInteractionsOptions::default();
    options.base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": format!("Bearer {token}")
    }))
    .ok();
    options
}

async fn spawn_slow_completed_server(delay: Duration) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind slow-body server: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("slow-body server address: {e}"));
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept slow-body request: {e}"));
        read_request(&mut socket).await;
        socket
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
            .await
            .unwrap_or_default();
        tokio::time::sleep(delay).await;
        socket
            .write_all(format!("{:x}\r\n", COMPLETED_SSE.len()).as_bytes())
            .await
            .unwrap_or_default();
        socket
            .write_all(COMPLETED_SSE.as_bytes())
            .await
            .unwrap_or_default();
        socket.write_all(b"\r\n0\r\n\r\n").await.unwrap_or_default();
        socket.flush().await.unwrap_or_default();
    });
    (format!("http://{address}"), task)
}

fn assert_answer_message(message: &ovo_ai::types::message::AssistantMessage, phase: &str) {
    assert_eq!(
        message.stop_reason,
        StopReason::Stop,
        "{phase}: {:?}",
        message.error_message
    );
    assert_eq!(
        ovo_ai::json::to_string(&message.content).unwrap_or_default(),
        r#"[{"type":"text","text":"answer"}]"#,
        "{phase}"
    );
}

/// parity: AI-PROVIDERS-ALL
#[tokio::test]
async fn google_interactions_wire() {
    for case in &vector_cases("vectors/ai/google-interactions-request.json") {
        check_request_case(case).await;
    }

    // The contract's terminal-state proof, plus malformed/framing failures:
    // completed -> stop, requires_action -> toolUse, incomplete -> length, and
    // [DONE], an empty body, invalid JSON or truncation never invent success.
    for name in [
        "completed-maps-stop-and-done-is-framing",
        "requires-action-maps-tooluse",
        "incomplete-maps-length",
        "done-alone-is-not-success",
        "empty-body",
        "duplicate-terminal-first-wins",
        "invalid-json-frame",
        "truncated-valid-step",
        "http-403-scope",
        "http-500-plain",
        "detail-conversion-object",
        "abort-on-first-response-suppresses-retry",
    ] {
        check_stream_case(&stream_case(name)).await;
    }

    // A zero timeout disables the header timer: the delayed response still succeeds.
    let (zero_timeout_message, zero_timeout_requests) =
        run_wiremock_once(200, COMPLETED_SSE, Some(0), Some(Duration::from_millis(80))).await;
    assert_eq!(zero_timeout_requests.len(), 1, "zero-timeout request count");
    assert_answer_message(&zero_timeout_message, "zero timeout");

    // A positive timeout expires while the response headers are delayed.
    let (header_timeout_message, _) = run_wiremock_once(
        200,
        COMPLETED_SSE,
        Some(20),
        Some(Duration::from_millis(250)),
    )
    .await;
    assert_eq!(header_timeout_message.stop_reason, StopReason::Error);
    assert_eq!(
        header_timeout_message.error_message.as_deref(),
        Some("Google response headers timed out after 20ms")
    );

    // Node clamps a timeout above the signed 32-bit timer range to 1 ms,
    // while the abort error still carries the caller's original timeout.
    let (overflow_timeout_message, _) = run_wiremock_once(
        200,
        COMPLETED_SSE,
        Some(3_000_000_000),
        Some(Duration::from_millis(250)),
    )
    .await;
    assert_eq!(overflow_timeout_message.stop_reason, StopReason::Error);
    assert_eq!(
        overflow_timeout_message.error_message.as_deref(),
        Some("Google response headers timed out after 3000000000ms")
    );
}

#[tokio::test]
async fn google_interactions_timeout_ignores_slow_body() {
    let (base_url, server_task) = spawn_slow_completed_server(Duration::from_millis(100)).await;
    let (model, context) = fixture(base_url);
    let api = new_api();
    let mut options = token_options("slow-body-marker-token");
    options.base.timeout_ms = Some(20);
    let message = tokio::time::timeout(
        Duration::from_secs(5),
        api.stream_with(&model, normalize_context(&context), options)
            .result(),
    )
    .await
    .unwrap_or_else(|e| panic!("slow body timed out externally: {e}"));
    assert_answer_message(&message, "slow body");
    server_task
        .await
        .unwrap_or_else(|e| panic!("slow-body server join: {e}"));
}

#[tokio::test]
async fn google_interactions_preserves_header_order_on_the_wire() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind header-order server: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("header-order server address: {e}"));
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept header-order request: {e}"));
        let request = read_request(&mut socket).await;
        socket
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{COMPLETED_SSE}",
                    COMPLETED_SSE.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap_or_default();
        request
    });
    let (model, context) = fixture(format!("http://{address}"));
    let api = new_api();
    let mut options = GoogleInteractionsOptions::default();
    options.base.identity = serde_json::from_value(serde_json::json!({
        "userAgent": { "custom": "parity-agent/1.0" }
    }))
    .ok();
    options.base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": "Bearer header-order-marker-token",
        "x-first": "one",
        "x-latin1": "café",
        "user-agent": "override-agent/2.0",
        "accept": null,
        "x-trim": " \ttrimmed\t ",
        "X-Last": "two",
        "2": "two",
        "1": "one",
        "10": "ten"
    }))
    .ok();
    let message = api
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_answer_message(&message, "header order");
    let request = server
        .await
        .unwrap_or_else(|e| panic!("header-order server join: {e}"));
    let request_text = String::from_utf8_lossy(&request);
    let head = request_text.split("\r\n\r\n").next().unwrap_or_default();
    let lines = head.lines().collect::<Vec<_>>();
    let positions = [
        "1:",
        "2:",
        "10:",
        "content-type:",
        "authorization:",
        "x-first:",
        "x-latin1:",
        "user-agent:",
        "x-trim:",
        "x-last:",
    ]
    .into_iter()
    .map(|name| {
        lines
            .iter()
            .position(|line| line.starts_with(name))
            .unwrap_or_else(|| panic!("missing {name} in\n{head}"))
    })
    .collect::<Vec<_>>();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "adapter header order in\n{head}"
    );
    assert!(
        head.contains("x-trim: trimmed\r\n"),
        "fetch trims edge HTTP whitespace without touching the interior: {head}"
    );
    let latin1_header = b"x-latin1: caf\xe9\r\n";
    assert!(
        request
            .windows(latin1_header.len())
            .any(|window| window == latin1_header),
        "fetch writes Latin-1 header text as single bytes: {request:?}"
    );
}

#[tokio::test]
async fn google_interactions_null_content_type_uses_fetch_string_default() {
    let server = serve_completed().await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let mut options = token_options("content-type-null-marker-token");
    options.base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": "Bearer content-type-null-marker-token",
        "content-type": null
    }))
    .ok();
    let message = api
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].headers["content-type"]
            .to_str()
            .unwrap_or_default(),
        "text/plain;charset=UTF-8"
    );
}

#[tokio::test]
async fn google_interactions_rejects_wide_header_before_dispatch() {
    let server = serve_completed().await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let mut options = token_options("wide-header-marker-token");
    options.base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": "Bearer wide-header-marker-token",
        "x-wide": "Ā"
    }))
    .ok();
    let payloads = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&payloads);
    options.base.on_payload = Some(Arc::new(move |_, _| {
        observed.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(None) })
    }));
    let message = api
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(
        message.error_message.as_deref(),
        Some(
            "Cannot convert argument to a ByteString because the character at index 0 has a value of 256 which is greater than 255."
        )
    );
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "an invalid fetch header must not reach the network"
    );
    assert_eq!(payloads.load(Ordering::SeqCst), 1, "hook precedes Fetch");
}

#[tokio::test]
async fn google_interactions_plain_fetch_redirects() {
    let redirecting = MockServer::start().await;
    Mock::given(method("POST"))
        .and(wiremock::matchers::path("/interactions:createPerUserQuota"))
        .respond_with(ResponseTemplate::new(307).insert_header("location", "/next"))
        .mount(&redirecting)
        .await;
    Mock::given(method("POST"))
        .and(wiremock::matchers::path("/next"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(COMPLETED_SSE, "text/event-stream"))
        .mount(&redirecting)
        .await;
    let (model, context) = fixture(redirecting.uri());
    let api = new_api();
    let redirect_options = token_options("redirect-marker-token");
    let redirect_message = api
        .stream_with(&model, normalize_context(&context), redirect_options)
        .result()
        .await;
    assert_answer_message(&redirect_message, "redirect");
    let requests = redirecting.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2);
    assert_ne!(
        requests[0].body.len(),
        0,
        "redirect source needs a transcript"
    );
    assert_eq!(requests[0].body, requests[1].body);
    assert_eq!(
        requests[0].headers["authorization"],
        requests[1].headers["authorization"]
    );
    assert_eq!(
        requests[1]
            .headers
            .get("referer")
            .and_then(|value| value.to_str().ok()),
        None,
        "plain fetch does not invent a referer"
    );

    // Undici's plain-fetch redirect budget is twenty followed redirects;
    // exhausting it is a transport failure, not a successful SSE response.
    let looping = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(307).insert_header(
            "location",
            format!("{}/interactions:createPerUserQuota", looping.uri()),
        ))
        .mount(&looping)
        .await;
    let (loop_model, loop_context) = fixture(looping.uri());
    let loop_options = token_options("redirect-loop-marker-token");
    let loop_message = api
        .stream_with(&loop_model, normalize_context(&loop_context), loop_options)
        .result()
        .await;
    assert_eq!(loop_message.stop_reason, StopReason::Error);
    let loop_error = loop_message.error_message.unwrap_or_default();
    assert!(loop_error.starts_with("fetch failed: "), "{loop_error}");
    assert!(loop_error.contains("redirect"), "{loop_error}");
    assert_eq!(
        looping.received_requests().await.unwrap_or_default().len(),
        21,
        "plain-fetch redirect budget"
    );
}

#[tokio::test]
async fn google_interactions_keeps_transcript_and_credentials_on_origin() {
    let target = serve_completed().await;
    let api = new_api();
    for (status, header) in [
        (307, None),
        (308, None),
        (307, Some("Api-Key")),
        (307, Some("X-Goog-Api-Key")),
        (307, Some("CF-Aig-Authorization")),
        (307, Some("X-Session-Token")),
    ] {
        let source = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(status).insert_header("location", target.uri()))
            .expect(1)
            .mount(&source)
            .await;
        let (model, context) = fixture(source.uri());
        let mut options = token_options("origin-only");
        if let Some(header) = header {
            options.base.headers.get_or_insert_default().insert(
                header.into(),
                Value::from(format!("Origin{:016x}", std::process::id())),
            );
        }
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        assert!(
            target
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "{status} sent transcript to another origin ({header:?})"
        );
        assert_eq!(result.error_message, Some(status.to_string()));
    }
}

fn recording_header(
    name: &'static str,
) -> (GoogleInteractionsOptions, Arc<Mutex<Vec<Option<String>>>>) {
    let mut options = token_options("duplicate-header-marker-token");
    options.base.max_retries = Some(1);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let recording = Arc::clone(&observed);
    options.base.on_response = Some(Arc::new(move |metadata, _model| {
        let value = metadata
            .headers
            .get(name)
            .and_then(Value::as_str)
            .map(str::to_owned);
        let recording = Arc::clone(&recording);
        Box::pin(async move {
            recording
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(value);
        })
    }));
    (options, observed)
}

#[tokio::test]
async fn google_interactions_combines_duplicate_retry_headers() {
    // Fetch's comma-joined value is neither override, so a plain 400 must not retry.
    let script = serde_json::json!({"responses":[{
        "status":400, "headers":{"x-should-retry":["false", "true"]},
        "chunks":[hex_chunk(r#"{"error":{"message":"Do not retry."}}"#)]
    }]});
    let (url, attempts, _server) = serve_stream_case(&script).await;
    let (model, context) = fixture(url);
    let (options, observed) = recording_header("x-should-retry");
    let message = new_api()
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(message.error_message.as_deref(), Some("400 Do not retry."));
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "duplicate x-should-retry values must combine before the override check"
    );
    assert_eq!(
        *observed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![Some(String::from("false, true"))],
        "onResponse observes fetch's comma-joined ordinary header value"
    );
}

#[tokio::test]
async fn google_interactions_offline_terminates_in_band() {
    let (model, context) = fixture(String::from("http://127.0.0.1:0"));
    let api = new_api();
    let message = api
        .stream_with(
            &model,
            normalize_context(&context),
            token_options("offline-marker-token"),
        )
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let offline_error = message.error_message.unwrap_or_default();
    assert!(offline_error.starts_with("fetch failed"), "{offline_error}");
    assert!(
        offline_error.len() > "fetch failed".len(),
        "{offline_error}"
    );
}

#[tokio::test]
async fn google_interactions_initial_signature_is_live_at_thinking_start() {
    assert_initial_signature("live-marker-token", "", Some("initial-sig")).await;
}

#[tokio::test]
async fn google_interactions_releases_clean_pending_signature() {
    // The original control overlaps: "initial-sig" ends with the token prefix "sig".
    for stop in ["", "data: {\"event_type\":\"step.stop\",\"index\":1}\n\n"] {
        assert_initial_signature("signature-live-marker-token", stop, None).await;
    }
}

async fn assert_initial_signature(token: &str, stop: &str, expected: Option<&str>) {
    let sse = [
        "event: interaction.start\n",
        "data: {\"event_type\":\"interaction.start\",\"interaction\":{\"id\":\"sig-live\",\"status\":\"in_progress\"}}\n\n",
        "event: step.start\n",
        "data: {\"event_type\":\"step.start\",\"index\":1,\"step\":{\"type\":\"thought\",\"signature\":\"initial-sig\"}}\n\n",
        stop,
        "event: interaction.completed\n",
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"sig-live\",\"status\":\"completed\"}}\n\n",
    ].concat();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let mut stream = api.stream_with(&model, normalize_context(&context), token_options(token));
    assert!(
        matches!(stream.next().await, Some(AssistantMessageEvent::Start)),
        "stream start"
    );
    assert!(
        matches!(
            stream.next().await,
            Some(AssistantMessageEvent::ThinkingStart { .. })
        ),
        "first observable thought"
    );
    let Some(AssistantContentBlock::Thinking(block)) = stream.partial().content.first() else {
        panic!("thinking block missing at thinking_start")
    };
    assert_eq!(
        block.thinking_signature.as_deref(),
        expected,
        "initial publication"
    );
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Stop, "clean thought");
    assert!(
        matches!(message.content.as_slice(), [AssistantContentBlock::Thinking(final_block)] if final_block.thinking_signature.as_deref() == Some("initial-sig")),
        "release at step stop or interaction completion"
    );
}

#[tokio::test]
async fn google_interactions_checks_replay_fields_before_publication() {
    let marker = format!("Replay{:016x}End", std::process::id());
    for split in 0..=marker.len() {
        let (initial, rest) = marker.split_at(split);
        let start = serde_json::json!({"event_type":"step.start","index":0,"step":{"type":"thought","signature":initial}});
        let mut events = vec![start];
        if !rest.is_empty() {
            let (first, second) = rest.split_at(rest.len() / 2);
            for piece in [first, second, "clean-suffix"] {
                events.push(serde_json::json!({"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":piece}}));
            }
            events.push(serde_json::json!({"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"kept"}}}));
            events.push(serde_json::json!({"event_type":"step.stop","index":0}));
        }
        assert_safe_replay(&marker, &marker, events, false).await;
    }
}

#[tokio::test]
async fn google_interactions_holds_credential_prefix_at_thinking_start() {
    let marker = format!("Replay{:016x}End", std::process::id());
    let token = format!("{marker}Btail");
    for (credential, prefix, tail) in [
        (token.clone(), "", "Btail"),
        (token.clone(), "signed-", "Btail"),
        (format!("key/{token}"), "key%2F", "Btail"),
        (format!("key\"{token}"), r#"key\""#, "Btail"),
        (format!("key/{token}"), r"key\u002f", "Btail"),
        (format!(r#"key\"{token}"#), "key\"", "Btail"),
        (token.clone(), "", r"\u0042tail"),
    ] {
        for split in 0..tail.len() {
            let (initial, rest) = tail.split_at(split);
            let events = vec![
                serde_json::json!({"event_type":"step.start","index":0,"step":{"type":"thought","signature":format!("{prefix}{marker}{initial}")}}),
                serde_json::json!({"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":rest}}),
                serde_json::json!({"event_type":"step.stop","index":0}),
            ];
            assert_safe_replay(&credential, &marker, events, false).await;
        }
    }
}

#[tokio::test]
async fn google_interactions_rechecks_open_signature_after_each_delta() {
    let marker = format!("Replay{:016x}End", std::process::id());
    let token = format!("{marker}Btail");
    for suffix in ["Btail", "clean"] {
        let mut body = String::from(
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\",\"signature\":\"safe-\"}}\n\n",
        );
        for piece in [marker.as_str(), suffix] {
            let signature = serde_json::json!({"type":"thought_signature","signature":piece});
            let summary = serde_json::json!({"type":"thought_summary","content":{"type":"text","text":"kept"}});
            for delta in [signature, summary] {
                let event = serde_json::json!({"event_type":"step.delta","index":0,"delta":delta});
                write!(body, "data: {event}\n\n").unwrap_or_else(|e| panic!("frame: {e}"));
            }
        }
        body.push_str("data: {\"event_type\":\"error\",\"error\":{\"message\":\"denied\"}}\n\n");
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .expect(1)
            .mount(&server)
            .await;
        let (model, context) = fixture(server.uri());
        let mut stream =
            new_api().stream_with(&model, normalize_context(&context), token_options(&token));
        let mut seen = Vec::new();
        while let Some(event) = stream.next().await {
            if matches!(
                event,
                AssistantMessageEvent::ThinkingDelta { .. } | AssistantMessageEvent::Error { .. }
            ) {
                let [AssistantContentBlock::Thinking(block)] = stream.partial().content.as_slice()
                else {
                    panic!("missing signed thought");
                };
                seen.push(block.thinking_signature.clone());
            }
        }
        let final_signature = (suffix == "clean").then(|| format!("safe-{marker}clean"));
        assert_eq!(seen, [None, final_signature.clone(), final_signature]);
    }
}

#[tokio::test]
async fn google_interactions_rejects_unsafe_call_identity() {
    let marker = format!("Tool{:016x}End", std::process::id());
    for field in ["id", "name"] {
        let mut step = serde_json::json!({"type":"function_call","id":"call1","name":"read"});
        step[field] = Value::from(format!("call-{marker}"));
        let start = serde_json::json!({"event_type":"step.start","index":0,"step":step});
        assert_safe_replay(&marker, &marker, vec![start], true).await;
    }
}

async fn assert_safe_replay(token: &str, marker: &str, mut events: Vec<Value>, tool: bool) {
    events.push(serde_json::json!({"event_type":"error","error":{"message":"denied"}}));
    let mut body = String::new();
    for event in &events {
        write!(body, "data: {event}\n\n").unwrap_or_else(|e| panic!("frame: {e}"));
    }
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string(body))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let mut options = token_options("overridden");
    options.base.headers.get_or_insert_default().insert(
        "AUTHORIZATION".into(),
        Value::from(format!("Bearer {token}")),
    );
    let signal = tokio_util::sync::CancellationToken::new();
    let (_, raw) = install_stream_observers(&mut options, &signal, false);
    let mut stream = new_api().stream_with(&model, normalize_context(&context), options);
    let mut errors = 0;
    while let Some(event) = stream.next().await {
        errors += usize::from(matches!(event, AssistantMessageEvent::Error { .. }));
        assert!(
            !matches!(event, AssistantMessageEvent::ToolcallStart { .. }),
            "unsafe tool published"
        );
        assert_no_replay_echo(stream.partial(), marker);
        assert!(
            !format!("{event:?}").contains(marker),
            "echo in event Debug"
        );
    }
    let result = stream.result().await;
    assert_eq!(errors, 1, "single terminal");
    assert_no_replay_echo(&result, marker);
    let expected = if tool {
        assert_eq!(result.content.len(), 0, "no unsafe tool in result");
        events.truncate(1);
        "Invalid Google function call identity"
    } else {
        assert!(
            matches!(
                result.content.as_slice(),
                [AssistantContentBlock::Thinking(_)]
            ),
            "thought content retained"
        );
        "denied"
    };
    assert_eq!(
        result.error_message.as_deref(),
        Some(expected),
        "terminal cause"
    );
    assert!(
        raw.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice()
            == events,
        "raw callback changed"
    );
}

fn assert_no_replay_echo(message: &ovo_ai::types::message::AssistantMessage, marker: &str) {
    assert!(
        !format!("{message:?}").contains(marker),
        "echo in message Debug"
    );
    let serialized =
        ovo_ai::json::to_string(message).unwrap_or_else(|e| panic!("message JSON: {e}"));
    assert!(!serialized.contains(marker), "echo in message JSON");
    assert!(
        !serialized.contains("thinkingSignature"),
        "unsafe or incomplete signature published"
    );
}

#[tokio::test]
async fn google_interactions_cancellation_midstream() {
    // Cancellation during the streamed body is prompt and preserves the
    // partial content that was already observable.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind cancellation server: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("cancellation server address: {e}"));
    let (model, context) = fixture(format!("http://{address}"));
    let api = new_api();
    let signal = tokio_util::sync::CancellationToken::new();
    let mut options = token_options("cancellation-marker-token");
    options.base.signal = Some(signal.clone());
    let mut stream = api.stream_with(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept cancellation request: {e}"));
        read_request(&mut socket).await;
        socket
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
            .await
            .unwrap_or_default();
        let sse = concat!(
            "event: step.start\n",
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n",
            "event: step.delta\n",
            "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"kept\"}}\n\n"
        );
        socket
            .write_all(format!("{:x}\r\n", sse.len()).as_bytes())
            .await
            .unwrap_or_default();
        socket.write_all(sse.as_bytes()).await.unwrap_or_default();
        socket.write_all(b"\r\n").await.unwrap_or_default();
        socket.flush().await.unwrap_or_default();
        assert!(matches!(stream.next().await, Some(AssistantMessageEvent::Start)));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::TextStart { .. })
        ));
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::TextDelta { ref delta, .. }) if delta == "kept"
        ));
        signal.cancel();
        assert!(matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Error { .. })
        ));
        assert!(stream.next().await.is_none());
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Aborted);
        assert_eq!(
            message.error_message.as_deref(),
            Some("This operation was aborted")
        );
        assert_eq!(
            ovo_ai::json::to_string(&message.content).unwrap_or_default(),
            r#"[{"type":"text","text":"kept"}]"#
        );
        drop(socket);
    })
    .await
    .unwrap_or_else(|e| panic!("mid-stream cancellation timed out: {e}"));
}

#[tokio::test]
async fn google_interactions_duplicate_retry_after_uses_fetch_get_value() {
    // Fetch `Headers.get` comma-joins duplicates. `"1, 300"` is NaN rather
    // than a reset timestamp, so the plain 429 remains per-minute retryable;
    // a last-wins bug would instead see the second 300 and stop.
    let script = serde_json::json!({"responses":[
        {"status":429, "headers":{"retry-after":["1", "300"]},
         "chunks":[hex_chunk(r#"{"error":{"message":"Too many requests."}}"#)]},
        {"status":200, "chunks":[hex_chunk(COMPLETED_SSE)]}
    ]});
    let (url, attempts, _server) = serve_stream_case(&script).await;
    let (model, context) = fixture(url);
    let (options, observed) = recording_header("retry-after");
    let message = new_api()
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    assert_eq!(attempts.load(Ordering::SeqCst), 2, "retry attempt count");
    assert_eq!(
        observed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        [Some(String::from("1, 300")), None]
    );
}

async fn assert_payload_hook_cancellation() {
    // Payload hook: cancellation must win before the first dispatch.
    let server = MockServer::start().await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let signal = tokio_util::sync::CancellationToken::new();
    let entered = Arc::new(Notify::new());
    let hook_entered = Arc::clone(&entered);
    let mut options = token_options("pending-payload-hook-marker");
    options.base.signal = Some(signal.clone());
    options.base.on_payload = Some(Arc::new(move |_, _| {
        let hook_notify = Arc::clone(&hook_entered);
        Box::pin(async move {
            hook_notify.notify_one();
            std::future::pending::<Result<Option<Value>, ovo_ai::options::TransformError>>().await
        })
    }));
    let stream = api.stream_with(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .unwrap_or_else(|_| panic!("payload hook did not start"));
    signal.cancel();
    let message = tokio::time::timeout(Duration::from_secs(1), stream.result())
        .await
        .unwrap_or_else(|_| panic!("pending payload hook outlived cancellation"));
    assert_eq!(
        message.stop_reason,
        StopReason::Aborted,
        "payload cancellation stop reason"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Request aborted"),
        "payload cancellation error"
    );
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "payload hook cancellation dispatched a request"
    );
}

async fn assert_response_hook_cancellation() {
    // Response hook: the one arrived response must not become a retry.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_string("try again"))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let signal = tokio_util::sync::CancellationToken::new();
    let entered = Arc::new(Notify::new());
    let hook_entered = Arc::clone(&entered);
    let mut options = token_options("pending-response-hook-marker");
    options.base.signal = Some(signal.clone());
    options.base.max_retries = Some(1);
    options.base.on_response = Some(Arc::new(move |_, _| {
        let hook_notify = Arc::clone(&hook_entered);
        Box::pin(async move {
            hook_notify.notify_one();
            std::future::pending::<()>().await;
        })
    }));
    let stream = api.stream_with(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .unwrap_or_else(|_| panic!("response hook did not start"));
    signal.cancel();
    let message = tokio::time::timeout(Duration::from_secs(1), stream.result())
        .await
        .unwrap_or_else(|_| panic!("pending response hook outlived cancellation"));
    assert_eq!(
        message.stop_reason,
        StopReason::Aborted,
        "response cancellation stop reason"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Request aborted"),
        "response cancellation error"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "cancelled response hook must not retry"
    );
}

async fn assert_provider_hook_cancellation() {
    // Provider-event hook: cancellation wins while the first raw event is
    // still blocked before conversion.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(COMPLETED_SSE, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let signal = tokio_util::sync::CancellationToken::new();
    let entered = Arc::new(Notify::new());
    let hook_entered = Arc::clone(&entered);
    let mut options = token_options("pending-provider-hook-marker");
    options.base.signal = Some(signal.clone());
    options.base.on_provider_stream_event = Some(Arc::new(move |_, _| {
        let hook_notify = Arc::clone(&hook_entered);
        Box::pin(async move {
            hook_notify.notify_one();
            std::future::pending::<()>().await;
        })
    }));
    let stream = api.stream_with(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .unwrap_or_else(|_| panic!("provider-event hook did not start"));
    signal.cancel();
    let message = tokio::time::timeout(Duration::from_secs(1), stream.result())
        .await
        .unwrap_or_else(|_| panic!("pending provider-event hook outlived cancellation"));
    assert_eq!(
        message.stop_reason,
        StopReason::Aborted,
        "provider-event cancellation stop reason"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("This operation was aborted"),
        "provider-event cancellation error"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "cancelled provider-event hook must not dispatch again"
    );
}

#[tokio::test]
async fn google_interactions_cancellation_interrupts_pending_hooks() {
    assert_payload_hook_cancellation().await;
    assert_response_hook_cancellation().await;
    assert_provider_hook_cancellation().await;
}

#[tokio::test]
async fn google_interactions_stops_when_a_ready_hook_cancels() {
    let server = serve_completed().await;
    let (model, context) = fixture(server.uri());
    for phase in ["response", "step.delta", "interaction.completed"] {
        let signal = tokio_util::sync::CancellationToken::new();
        let mut options = token_options("cancel-ready");
        options.base.signal = Some(signal.clone());
        if phase == "response" {
            options.base.on_response = Some(Arc::new(move |_, _| {
                signal.cancel();
                Box::pin(async {})
            }));
        } else {
            options.base.on_provider_stream_event = Some(Arc::new(move |event, _| {
                if event["event_type"] == phase {
                    signal.cancel();
                }
                Box::pin(async {})
            }));
        }
        let mut stream = new_api().stream_with(&model, normalize_context(&context), options);
        let mut errors = 0;
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::Error { .. } => errors += 1,
                AssistantMessageEvent::Done { .. } => panic!("success after {phase} abort"),
                _ => assert_ne!(phase, "response", "started after response hook aborted"),
            }
        }
        let result = stream.result().await;
        assert_eq!(errors, 1, "{phase}");
        assert_eq!(result.stop_reason, StopReason::Aborted, "{phase}");
        assert!(result.raw_stop_reason.is_none(), "{phase}");
        if phase == "step.delta" {
            assert_eq!(
                ovo_ai::json::to_string(&result.content).unwrap_or_default(),
                r#"[{"type":"text","text":""}]"#
            );
        }
    }
}

#[tokio::test]
async fn google_interactions_payload_hook_runs_once_across_retries() {
    let retry_case = stream_case("http-429-per-minute-retries");
    let (base_url, attempts, _server) = serve_stream_case(&retry_case).await;
    let (model, context) = fixture(base_url);
    let api = new_api();
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let counting_hook = Arc::clone(&hook_calls);
    let mut options = token_options("payload-hook-marker-token");
    options.base.max_retries = Some(1);
    options.base.on_payload = Some(Arc::new(move |params, _model| {
        counting_hook.fetch_add(1, Ordering::SeqCst);
        let params = params.clone();
        Box::pin(async move { Ok(Some(params)) })
    }));
    let message = api
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1, "payload hook count");
    assert_eq!(attempts.load(Ordering::SeqCst), 2, "retry attempt count");
}

#[tokio::test]
async fn google_interactions_entrypoints_share_transport() {
    // `stream` and `stream_with` with the same base options are byte-identical;
    // `stream_simple` only adds its documented reasoning control.
    let server = serve_completed().await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let mut base = StreamOptions::default();
    base.headers = serde_json::from_value(serde_json::json!({
        "Authorization": "Bearer entry-point-marker-token"
    }))
    .ok();
    let transcript = || normalize_context(&context);
    let trait_message = ChatApi::stream(&api, &model, transcript(), base.clone())
        .result()
        .await;
    let mut native_options = GoogleInteractionsOptions::default();
    native_options.base = base.clone();
    let native_message = api
        .stream_with(&model, transcript(), native_options)
        .result()
        .await;
    let mut simple = SimpleStreamOptions::default();
    simple.base = base;
    simple.reasoning = Some(ovo_ai::types::model::ThinkingLevel::Low);
    let simple_message = ChatApi::stream_simple(&api, &model, transcript(), simple)
        .result()
        .await;
    for (name, message) in [
        ("stream", trait_message),
        ("stream_with", native_message),
        ("stream_simple", simple_message),
    ] {
        assert_answer_message(&message, name);
    }
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 3, "entry-point request count");
    assert_eq!(
        requests[0].body, requests[1].body,
        "stream/stream_with body"
    );
    let simple_body = String::from_utf8_lossy(&requests[2].body);
    assert!(
        simple_body.contains(r#""thinking_level":"low""#)
            && simple_body.contains(r#""thinking_summaries":"auto""#),
        "stream_simple body: {simple_body}"
    );
    for request in &requests {
        assert_eq!(
            request.url.path(),
            "/interactions:createPerUserQuota",
            "entry-point path"
        );
        assert_eq!(
            request
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok()),
            Some("Bearer entry-point-marker-token"),
            "entry-point authorization"
        );
    }
}

#[tokio::test]
async fn google_interactions_headers_are_per_call() {
    // Neither the adapter nor a restarted adapter over the same HTTP pool
    // retains the preceding bearer token.
    let server = serve_completed().await;
    let (model, context) = fixture(server.uri());
    let shared_http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    for (index, token) in ["first-marker", "second-marker"].iter().enumerate() {
        let api = GoogleInteractionsApi::new(Arc::clone(&shared_http));
        let message = api
            .stream_with(&model, normalize_context(&context), token_options(token))
            .result()
            .await;
        assert_answer_message(&message, &format!("per-call headers {index}"));
    }
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2, "per-call header request count");
    for (request, token) in requests
        .iter()
        .zip(["Bearer first-marker", "Bearer second-marker"])
    {
        assert_eq!(
            request
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok()),
            Some(token),
            "authorization must come only from this call"
        );
    }
}

#[tokio::test]
async fn google_interactions_errors_redact_credentials() {
    let marker = format!("Echo{:016x}", std::process::id());
    let generated = format!("{marker}Btail");
    for limit in [4_000, 65_536] {
        for delta in 0..=2 {
            let prefix = "x".repeat(limit - marker.len() - delta);
            let body = format!("{prefix}{generated}");
            let error = echo_error(
                500,
                &body,
                &generated,
                &marker,
                limit - delta,
                "AUTHORIZATION",
            )
            .await;
            if limit == 65_536 {
                assert_eq!(error, "500 response body exceeded 65536 bytes");
            }
        }
    }
    for (status, body) in [
        (500, format!("denied {generated}")),
        (
            200,
            format!(
                "data: {{\"event_type\":\"error\",\"error\":{{\"message\":\"denied {generated}\"}}}}\n\n"
            ),
        ),
        (
            200,
            format!(
                "data: {{\"event_type\":\"interaction.completed\",\"interaction\":{{\"id\":\"{generated}\",\"status\":\"denied {generated}\"}}}}\n\n"
            ),
        ),
    ] {
        let error = echo_error(status, &body, &generated, &marker, 4, "x-session-token").await;
        assert!(error.contains("denied <redacted>"));
    }
    let token = "credential-marker-token";
    for (status, content_type, body) in [
        (500, "text/plain", format!("echo Bearer {token}")),
        (
            200,
            "text/event-stream",
            format!(
                "event: error\ndata: {{\"event_type\":\"error\",\"error\":{{\"message\":\"echo Bearer {token}\"}}}}\n\n"
            ),
        ),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(status)
                    .insert_header("content-type", content_type)
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        let (model, context) = fixture(server.uri());
        let api = new_api();
        let options = token_options(token);
        let debug = format!("{options:?}");
        assert!(
            !debug.contains(token),
            "credential in options Debug: {debug}"
        );
        let message = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        let error = message.error_message.as_deref().unwrap_or_default();
        assert!(error.contains("<redacted>"), "{error}");
        assert!(!error.contains(token), "{error}");
        let serialized = ovo_ai::json::to_string(&message).unwrap_or_default();
        assert!(
            !serialized.contains(token),
            "credential in serialized result: {serialized}"
        );
    }
}

#[tokio::test]
async fn google_interactions_stream_error_conversion() {
    for (label, expected) in [("number", "429"), ("array", "overloaded")] {
        let case = stream_case(&format!("stream-error-{label}"));
        for (token, display) in [("control", expected), (expected, "<redacted>")] {
            let (url, calls, _server) = serve_stream_case(&case).await;
            let (model, context) = fixture(url);
            let result = new_api()
                .stream_with(&model, normalize_context(&context), token_options(token))
                .result()
                .await;
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(result.error_message.as_deref(), Some(display), "{label}");
            assert!(
                ovo_ai::retry::is_retryable_assistant_error(&result),
                "{label}"
            );
        }
    }
}

#[tokio::test]
async fn google_interactions_terminal_metadata_redacts_credentials() {
    for header_name in ["x-goog-api-key", "api-key", "x-api-key"] {
        let secret = format!("{header_name}-echo-marker");
        let sse = format!(
            "event: interaction.completed\ndata: {{\"event_type\":\"interaction.completed\",\"interaction\":{{\"id\":\"id-{secret}\",\"status\":\"{secret}\"}}}}\n\n"
        );
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;
        let (model, context) = fixture(server.uri());
        let api = new_api();
        let mut options = GoogleInteractionsOptions::default();
        let mut headers = serde_json::Map::new();
        headers.insert(
            String::from("Authorization"),
            Value::from("Bearer terminal-metadata-marker"),
        );
        headers.insert(
            header_name.to_owned(),
            Value::from(format!("overridden-{secret}")),
        );
        headers.insert(header_name.to_uppercase(), Value::from(secret.clone()));
        options.base.headers = Some(headers);
        let mut stream = api.stream_with(&model, normalize_context(&context), options);
        let mut surfaces = Vec::new();
        while let Some(event) = stream.next().await {
            surfaces.push(format!("event: {event:?}"));
            surfaces.push(
                ovo_ai::json::to_string(stream.partial())
                    .unwrap_or_else(|e| panic!("partial: {e}")),
            );
        }
        let message = stream.result().await;
        surfaces.push(format!("result debug: {message:?}"));
        surfaces
            .push(ovo_ai::json::to_string(&message).unwrap_or_else(|e| panic!("result json: {e}")));
        assert_eq!(message.stop_reason, StopReason::Error);
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.contains("<redacted>")),
            "terminal error is not redacted: {:?}",
            message.error_message
        );
        for surface in surfaces {
            assert!(
                !surface.contains(&secret),
                "credential echoed into public surface: {surface}"
            );
        }
    }

    // Clean control: ordinary terminal metadata is neither redacted nor
    // mistaken for a credential merely because redaction is active.
    let sse = r#"event: interaction.completed
data: {"event_type":"interaction.completed","interaction":{"id":"interaction-clean","status":"backend-failure"}}

"#;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let message = api
        .stream_with(
            &model,
            normalize_context(&context),
            token_options("clean-control-marker"),
        )
        .result()
        .await;
    assert_eq!(message.response_id.as_deref(), Some("interaction-clean"));
    assert_eq!(message.raw_stop_reason.as_deref(), Some("backend-failure"));
    assert_eq!(
        message.error_message.as_deref(),
        Some("Interaction ended with status backend-failure")
    );
    assert!(
        !message
            .error_message
            .as_deref()
            .unwrap_or_default()
            .contains("<redacted>"),
        "clean terminal metadata was over-redacted"
    );
}

#[tokio::test]
async fn google_interactions_classifies_reason_before_redaction() {
    let token = "SERVICE_DISABLED";
    let body = r#"{"error":{"message":"Permission denied.","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"SERVICE_DISABLED"}]}}"#;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403).set_body_string(body))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let message = api
        .stream_with(&model, normalize_context(&context), token_options(token))
        .result()
        .await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("403 Permission denied. The Google AI Ultra plan is currently unavailable in Pi."),
        "credential redaction must not change the original ErrorInfo classification"
    );
}

#[tokio::test]
async fn google_interactions_redacts_credentials_before_display_truncation() {
    let token = "truncation-boundary-marker-token";
    let prefix = "x".repeat(3_990);
    let body = format!("{prefix}{token} trailing text");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_string(body))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let message = api
        .stream_with(&model, normalize_context(&context), token_options(token))
        .result()
        .await;
    let error = message.error_message.as_deref().unwrap_or_default();
    assert!(!error.contains(token), "{error}");
    assert!(
        !error.contains(&token[..10]),
        "truncated credential prefix survived: {error}"
    );
    assert!(error.contains("<redacted>"), "{error}");
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 1, "boundary error dispatch count");
}

#[tokio::test]
async fn google_interactions_redaction_does_not_leak_credential_length() {
    let mut diagnostics = Vec::new();
    for size in [17, 233] {
        let marker = format!("Hidden{:016x}", std::process::id());
        let secret = format!("{marker}{}", "B".repeat(size));
        let body = format!(
            r#"{{"error":{{"message":"{}{secret}"}}}}"#,
            "x".repeat(66_000)
        );
        diagnostics.push(echo_error(500, &body, &secret, &marker, 65_536, "AUTHORIZATION").await);
    }
    assert_eq!(diagnostics[0], diagnostics[1]);
    assert_eq!(diagnostics[0], "500 response body exceeded 65536 bytes");
    let token = "x".repeat(4_500);
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_string(&token))
        .expect(1)
        .mount(&server)
        .await;
    let (model, context) = fixture(server.uri());
    let api = new_api();
    let message = api
        .stream_with(&model, normalize_context(&context), token_options(&token))
        .result()
        .await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("500 <redacted>"),
        "redaction must not leak the original credential length"
    );
}

#[tokio::test]
async fn google_interactions_proxy_errors_do_not_leak_userinfo() {
    let secret = "proxy-password-marker";
    let server = MockServer::start().await;
    let (model, context) = fixture(server.uri());
    let mut env = serde_json::Map::new();
    env.insert(
        String::from("http_proxy"),
        Value::from(format!("http://proxy-user:{secret}@127.0.0.1:bad/")),
    );
    let mut config = HttpClientConfig::default();
    config.env = Some(env);
    let api = GoogleInteractionsApi::new(Arc::new(HttpClient::new(config)));
    let message = api
        .stream_with(
            &model,
            normalize_context(&context),
            token_options("proxy-request-marker"),
        )
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error);
    let serialized = ovo_ai::json::to_string(&message).unwrap_or_default();
    let debug = format!("{message:?}");
    assert!(!serialized.contains(secret), "{serialized}");
    assert!(!debug.contains(secret), "{debug}");
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "malformed proxy must fail before dispatch"
    );
}

fn hex_chunk(text: &str) -> String {
    text.as_bytes().iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap_or_else(|e| panic!("hex: {e}"));
        out
    })
}

async fn echo_error(
    status: u16,
    body: &str,
    token: &str,
    marker: &str,
    split: usize,
    header: &str,
) -> String {
    let script = serde_json::json!({"responses":[{"status":status,"chunks":[hex_chunk(&body[..split]),hex_chunk(&body[split..])]}]});
    let (url, calls, _server) = serve_stream_case(&script).await;
    let (model, context) = fixture(url);
    let mut options = token_options("unused");
    let headers = options
        .base
        .headers
        .as_mut()
        .unwrap_or_else(|| panic!("missing headers"));
    headers.insert("X-Session-Token".into(), Value::from("unused"));
    let value = if header == "AUTHORIZATION" {
        format!("Bearer {token}")
    } else {
        token.to_owned()
    };
    headers.insert(header.into(), Value::from(value));
    let mut stream = new_api().stream_with(&model, normalize_context(&context), options);
    let mut errors = 0;
    while let Some(event) = stream.next().await {
        errors += usize::from(matches!(event, AssistantMessageEvent::Error { .. }));
        let partial = stream.partial();
        for surface in [
            format!("{event:?}{partial:?}"),
            ovo_ai::json::to_string(partial).unwrap_or_default(),
            ovo_ai::json::to_string(&event).unwrap_or_default(),
        ] {
            assert!(
                !surface.contains(&marker[..8]),
                "credential prefix in stream"
            );
        }
    }
    let message = stream.result().await;
    assert_eq!(errors, 1, "terminal errors");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "echo dispatches");
    assert!(
        !format!("{message:?}").contains(&marker[..8]),
        "credential prefix in result Debug"
    );
    assert!(
        !ovo_ai::json::to_string(&message)
            .unwrap_or_default()
            .contains(&marker[..8]),
        "credential prefix in result JSON"
    );
    message.error_message.unwrap_or_default()
}

#[tokio::test]
async fn google_interactions_padded_denial() {
    check_stream_case(&stream_case("padded-denial")).await;
}

#[tokio::test]
async fn google_interactions_retry_after_range() {
    for zeros in [0, 9] {
        for (digit, power, suffix, calls) in
            [("8", 255, "", 1), ("1", 256, "", 2), ("1", 257, "g", 2)]
        {
            let header = format!(
                "0x{}{digit}{}{suffix}",
                "0".repeat(zeros),
                "0".repeat(power)
            );
            let script = serde_json::json!({"responses":[
                {"status":429, "headers":{"retry-after": header, "retry-after-ms":"1"},"chunks":[hex_chunk("denied")]},
                {"status":200, "chunks":[hex_chunk(COMPLETED_SSE)]}
            ]});
            let (url, count, _server) = serve_stream_case(&script).await;
            let (model, context) = fixture(url);
            let mut options = token_options("test");
            options.base.max_retries = Some(1);
            let result = new_api()
                .stream_with(&model, normalize_context(&context), options)
                .result()
                .await;
            assert_eq!(count.load(Ordering::SeqCst), calls, "power: {power}");
            if calls == 1 {
                assert!(
                    result
                        .error_message
                        .unwrap_or_default()
                        .contains("allowance reached")
                );
            } else {
                assert_answer_message(&result, "overflow or invalid digit");
            }
        }
    }
}

#[tokio::test]
async fn google_interactions_usage_range() {
    for (fields, valid) in [
        (
            r#""total_input_tokens":1e2,"total_output_tokens":50.0,"total_cached_tokens":null,"total_tokens":18446744073709551615"#,
            true,
        ),
        (r#""total_tokens":1.00000000000000001"#, false),
        (r#""total_tokens":-1e-400"#, false),
        (r#""total_input_tokens":1e-400"#, false),
        (r#""total_cached_tokens":0.000000000000000001"#, false),
        (r#""total_output_tokens":9007199254740992.5"#, false),
        (r#""total_thought_tokens":18446744073709551616.0"#, false),
        (r#""total_input_tokens":1.5"#, false),
        (r#""total_output_tokens":-1"#, false),
        (r#""total_thought_tokens":"1""#, false),
        (r#""total_cached_tokens":false"#, false),
        (r#""total_tokens":18446744073709551616"#, false),
        (r#""total_input_tokens":1,"total_cached_tokens":2"#, false),
        (
            r#""total_output_tokens":18446744073709551615,"total_thought_tokens":1"#,
            false,
        ),
    ] {
        let body = format!(
            "data: {{\"event_type\":\"step.start\",\"index\":0,\"step\":{{\"type\":\"model_output\"}}}}\n\ndata: {{\"event_type\":\"step.delta\",\"index\":0,\"delta\":{{\"type\":\"text\",\"text\":\"before\"}}}}\n\ndata: {{\"event_type\":\"interaction.completed\",\"interaction\":{{\"status\":\"completed\",\"usage\":{{{fields}}}}}}}\n\n{COMPLETED_SSE}"
        );
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .expect(1)
            .mount(&server)
            .await;
        let (model, context) = fixture(server.uri());
        let mut stream =
            new_api().stream_with(&model, normalize_context(&context), token_options("test"));
        let mut terminals = (0, 0);
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::Done { .. } => terminals.0 += 1,
                AssistantMessageEvent::Error { .. } => terminals.1 += 1,
                _ => {}
            }
        }
        let result = stream.result().await;
        assert!(
            ovo_ai::json::to_string(&result.content)
                .unwrap_or_default()
                .contains("before")
        );
        if valid {
            assert_eq!(terminals, (1, 0));
            assert_eq!(
                (
                    result.usage.input,
                    result.usage.output,
                    result.usage.total_tokens
                ),
                (100, 50, u64::MAX)
            );
            assert!(
                (result.usage.cost.total - 0.000_155).abs() < 1e-12,
                "catalog cost for 100 input and 50 output"
            );
        } else {
            assert_eq!(terminals, (0, 1), "{fields}");
            assert_eq!(
                result.usage,
                ovo_ai::types::usage::Usage::default(),
                "no invalid usage: {fields}"
            );
        }
    }
}

#[tokio::test]
async fn google_interactions_usage_uses_repaired_frame() {
    for key in [r"\ufffd", r"\ud800", r"\udfff"] {
        for (count, expected) in [("7", 7), ("9007199254740993.0", 9_007_199_254_740_993)] {
            let frame = format!(
                r#"{{"{key}":0,"event_type":"interaction.completed","interaction":{{"{key}":1,"status":"completed","usage":{{"{key}":2,"total_tokens":99,"total\u005ftokens":{count}}}}}}}"#
            );
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_string(format!("data: {frame}\n\n")),
                )
                .expect(1)
                .mount(&server)
                .await;
            let (model, context) = fixture(server.uri());
            let mut options = token_options("test");
            let (_, raw) = install_stream_observers(
                &mut options,
                &tokio_util::sync::CancellationToken::new(),
                false,
            );
            let result = new_api()
                .stream_with(&model, normalize_context(&context), options)
                .result()
                .await;
            let events = raw
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(events.len(), 1, "one raw completion");
            assert_eq!(events[0]["\u{fffd}"], 0, "repaired hook key");
            assert_eq!(
                events[0]["interaction"]["usage"]["total_tokens"].as_f64(),
                count.parse::<f64>().ok(),
                "hook number"
            );
            assert_eq!(result.stop_reason, StopReason::Stop, "{key}: {count}");
            assert_eq!(result.usage.total_tokens, expected, "{key}: {count}");
        }
    }
}

#[tokio::test]
async fn google_interactions_usage_range_exact_decimals() {
    for value in [0, 1, 9_007_199_254_740_993, u64::MAX - 1, u64::MAX] {
        for literal in [
            format!("{value}.0"),
            format!("{}e-3", u128::from(value) * 1000),
            format!("0.{value}e{}", value.to_string().len()),
        ] {
            let body = format!(
                "data: {{\"event_type\":\"interaction.completed\",\"interaction\":{{\"status\":\"completed\",\"usage\":{{\"total_input_tokens\":{literal},\"total_tokens\":{literal}}}}}}}\n\n{COMPLETED_SSE}"
            );
            let (result, requests) = run_wiremock_once(200, &body, None, None).await;
            assert_eq!(requests.len(), 1);
            assert_eq!(result.stop_reason, StopReason::Stop, "{literal}");
            assert_eq!(
                (result.usage.input, result.usage.total_tokens),
                (value, value),
                "{literal}"
            );
        }
    }
}

#[tokio::test]
async fn google_interactions_cancels_error_reads_and_backoff() {
    for length in [100, 7] {
        tokio::time::timeout(Duration::from_secs(5), cancel_http_failure(length))
            .await
            .unwrap_or_else(|e| panic!("cancellation stalled at length {length}: {e}"));
    }
}

async fn cancel_http_failure(length: usize) {
    use tokio::io::AsyncReadExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"));
    let (model, context) = fixture(format!("http://{address}"));
    let signal = tokio_util::sync::CancellationToken::new();
    let headers_seen = Arc::new(Notify::new());
    let observed = Arc::clone(&headers_seen);
    let mut options = token_options("test");
    options.base.signal = Some(signal.clone());
    options.base.max_retries = Some(1);
    options.base.on_response = Some(Arc::new(move |_, _| {
        observed.notify_one();
        Box::pin(async {})
    }));
    let mut stream = new_api().stream_with(&model, normalize_context(&context), options);
    let mut socket = send_error_prefix(&listener, length).await;
    headers_seen.notified().await;
    // The complete response closes its connection before the backoff
    // expires; the short response can only be released by cancellation.
    if length == 7 {
        assert_eq!(
            socket.read(&mut [0]).await.ok(),
            Some(0),
            "response released"
        );
    }
    signal.cancel();
    assert!(
        matches!(
            stream.next().await,
            Some(AssistantMessageEvent::Error { .. })
        ),
        "one aborted error"
    );
    assert!(stream.next().await.is_none(), "single terminal");
    let result = stream.result().await;
    assert_eq!(result.stop_reason, StopReason::Aborted, "length {length}");
    assert_eq!(
        result.error_message.as_deref(),
        Some("Request aborted"),
        "safe cancellation"
    );
    assert!(
        !matches!(socket.read(&mut [0]).await, Ok(1..)),
        "cancel drops the socket"
    );
    assert!(
        futures::poll!(std::pin::pin!(listener.accept())).is_pending(),
        "no retry"
    );
}

#[tokio::test]
async fn google_interactions_recovery_survives_withholding() {
    for (status, text, retry, overflow) in [
        (500, "insufficient_quota", false, false),
        (500, "billing", false, false),
        (500, "busy", true, false),
        (400, "network error", true, false),
        (400, "context window exceeded", false, true),
        (400, "context window exceeded rate limit", true, false),
    ] {
        for length in [0, 65_536 - text.len(), 65_537 - text.len(), 66_000] {
            let message = format!("{}{text}", "x".repeat(length));
            for body in [
                message.clone(),
                format!(r#"{{"error":{{"message":"{message}"}}}}"#),
            ] {
                let (result, requests) = run_wiremock_once(status, &body, None, None).await;
                assert_eq!(requests.len(), 1);
                assert_eq!(
                    ovo_ai::retry::is_retryable_assistant_error(&result),
                    retry,
                    "{length}: {text}"
                );
                assert_eq!(
                    ovo_ai::overflow::is_context_overflow(&result, None),
                    overflow,
                    "{length}: {text}"
                );
                if message.len() > 65_536 {
                    assert_eq!(
                        result.error_message,
                        Some(format!("{status} response body exceeded 65536 bytes"))
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn google_interactions_recovery_spans_unbounded_matches() {
    for (status, text, retry, overflow) in [
        (
            500,
            format!("reached today's {} limit", "x".repeat(70_000)),
            false,
            false,
        ),
        (
            400,
            format!("request to {} failed, reason: denied", "a".repeat(70_000)),
            true,
            false,
        ),
        (
            400,
            format!(
                "input token count {} exceeds the maximum",
                "x".repeat(70_000)
            ),
            false,
            true,
        ),
        (
            400,
            format!("maximum context length is {} tokens", "9".repeat(70_000)),
            false,
            true,
        ),
        (
            400,
            format!(
                "maximum context length is {} tokens, too many requests",
                "9".repeat(70_000)
            ),
            true,
            false,
        ),
    ] {
        let (result, _) = run_wiremock_once(status, &text, None, None).await;
        assert_eq!(ovo_ai::retry::is_retryable_assistant_error(&result), retry);
        assert_eq!(
            ovo_ai::overflow::is_context_overflow(&result, None),
            overflow
        );
    }
}

#[tokio::test]
async fn google_interactions_classifies_wrapped_delay_cap() {
    for status in [408, 409] {
        for (text, retry) in [("denied", true), ("insufficient_quota", false)] {
            let (error, calls) = retry_after_failure(status, "61", text).await;
            assert_eq!(calls, 1);
            assert_eq!(
                error.error_message,
                Some(format!(
                    "Server requested 61s retry delay (max: 60s). {status} {text}"
                ))
            );
            assert_eq!(
                ovo_ai::retry::is_retryable_assistant_error(&error),
                retry,
                "{status}: {text}"
            );
        }
    }
}

// Use the existing Smithy HTTP-date formatter in the all-features suite.
#[cfg(feature = "bedrock")]
#[tokio::test]
async fn google_interactions_retry_deadline_passes_during_body() {
    use std::time::{SystemTime, UNIX_EPOCH};

    use aws_smithy_types::date_time::{DateTime, Format};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("address: {e}"));
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("first POST: {e}"));
        read_request(&mut socket).await;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|e| panic!("clock: {e}"));
        let deadline = UNIX_EPOCH + Duration::from_secs(now.as_secs() + 3);
        let date = DateTime::from(deadline)
            .fmt(Format::HttpDate)
            .unwrap_or_else(|e| panic!("date: {e}"));
        let headers = format!(
            "HTTP/1.1 500 Error\r\nRetry-After: {date}\r\nContent-Length: 6\r\nConnection: close\r\n\r\n"
        );
        socket
            .write_all(headers.as_bytes())
            .await
            .unwrap_or_else(|e| panic!("headers: {e}"));
        tokio::time::sleep(
            deadline
                .duration_since(SystemTime::now())
                .unwrap_or_default()
                + Duration::from_millis(50),
        )
        .await;
        socket
            .write_all(b"denied")
            .await
            .unwrap_or_else(|e| panic!("body: {e}"));
        let (mut retry, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("second POST: {e}"));
        read_request(&mut retry).await;
        write_scripted_response(
            &mut retry,
            &serde_json::json!({"status":200,"chunks":[hex_chunk(COMPLETED_SSE)]}),
        )
        .await;
    });
    let _server = tokio_util::task::AbortOnDropHandle::new(server);
    let (model, context) = fixture(format!("http://{address}"));
    let mut options = token_options("test");
    options.base.max_retries = Some(1);
    options.base.max_retry_delay_ms = Some(500.0);
    let (statuses, _) = install_stream_observers(
        &mut options,
        &tokio_util::sync::CancellationToken::new(),
        false,
    );
    let result = new_api()
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(
        statuses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        [500, 200],
        "retry after expired deadline"
    );
    assert_answer_message(&result, "deadline passed during read");
}

#[tokio::test]
async fn google_interactions_http_dates_use_server_delay() {
    #[cfg(feature = "bedrock")]
    {
        use aws_smithy_types::date_time::{DateTime, Format};

        let past = DateTime::from(std::time::SystemTime::now() - Duration::from_secs(600))
            .fmt(Format::HttpDate)
            .unwrap_or_else(|e| panic!("date: {e}"));
        for (zone, expected) in [("-00:59", 1), ("-0060", 1), ("-00:60", 2)] {
            assert_date_attempts(&past.replace("GMT", zone), expected).await;
        }
    }
    // UTC epoch seconds from Node 26 Date.parse for each spelling.
    for (zone, deadline) in [
        (" +0000", 4_070_908_800),
        (" UTC", 4_070_908_800),
        ("+0530", 4_070_889_000),
        (" +05:30", 4_070_889_000),
        (" GMT+0530", 4_070_889_000),
        (" UTC+0530", 4_070_889_000),
        ("-03:30", 4_070_921_400),
        (" -0330", 4_070_921_400),
        (" -03", 4_070_919_600),
        (" -00:59", 4_070_912_340),
        (" -00:60", 4_070_908_800),
        (" -0060", 4_070_912_400),
        (" +0399", 4_070_892_060),
        ("Z", 4_070_908_800),
        (" EST", 4_070_926_800),
    ] {
        assert_zone_deadline(zone, deadline).await;
    }
    for minute in 60..=99 {
        assert_zone_deadline(&format!(" GMT-03:{minute}"), 4_070_919_600).await;
        assert_zone_deadline(&format!(" UTC+03:{minute}"), 4_070_898_000).await;
    }
    let dates = [
        "Thu, 01 Jan 2099 00:00:00 GMT",
        "Thu Jan  1 00:00:00 2099",
        "Friday, 01-Jan-49 00:00:00 GMT",
        "Friday, 01-Jan-99 00:00:00 GMT",
    ];
    for date in dates.into_iter().flat_map(|date| {
        ["Jan", "JAN", "jan", "jAn"]
            .into_iter()
            .map(move |month| date.replace("Jan", month))
    }) {
        assert_date_attempts(&date, if date.contains("-99") { 2 } else { 1 }).await;
    }
}

async fn assert_date_attempts(date: &str, expected: usize) {
    let (result, calls) = retry_after_failure(500, date, "denied").await;
    assert_eq!(calls, expected, "{date}");
    if expected == 2 {
        assert_answer_message(&result, date);
    } else {
        assert!(
            result
                .error_message
                .as_deref()
                .is_some_and(|s| s.ends_with("retry delay (max: 60s). 500 denied")),
            "{date}"
        );
    }
}

#[tokio::test]
async fn google_interactions_retry_dates_match_node() {
    let dates = STREAMS["retryDates"]
        .as_array()
        .unwrap_or_else(|| panic!("missing Node deadlines"));
    assert!(dates.len() >= 51, "Node deadline and invalid date cases");
    for case in dates {
        let date = case["header"]
            .as_str()
            .unwrap_or_else(|| panic!("missing header"));
        if let Some(deadline) = case["deadlineMs"].as_u64().filter(|ms| *ms > epoch_ms()) {
            assert_date_deadline(date, deadline).await;
        } else {
            assert_date_attempts(date, 2).await;
        }
    }
}

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_else(|e| panic!("clock: {e}"))
        .as_millis()
        .try_into()
        .unwrap_or_else(|e| panic!("millis: {e}"))
}

async fn assert_zone_deadline(zone: &str, deadline: u64) {
    assert_date_deadline(&format!("Thu, 01 Jan 2099 00:00:00{zone}"), deadline * 1000).await;
}

async fn assert_date_deadline(date: &str, deadline: u64) {
    let before = epoch_ms();
    let (result, calls) = retry_after_failure(500, date, "denied").await;
    let after = epoch_ms();
    assert_eq!(calls, 1, "{date}");
    let delay = result
        .error_message
        .as_deref()
        .and_then(|s| s.strip_prefix("Server requested "))
        .and_then(|s| s.strip_suffix("s retry delay (max: 60s). 500 denied"))
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("missing delay cap for {date}"));
    assert!(
        ((deadline - after).div_ceil(1000)..=(deadline - before).div_ceil(1000)).contains(&delay),
        "{date}: requested {delay}s"
    );
}

async fn retry_after_failure(
    status: u16,
    header: &str,
    text: &str,
) -> (ovo_ai::types::message::AssistantMessage, usize) {
    let script = serde_json::json!({"responses":[
        {"status":status, "headers":{"retry-after": header}, "chunks":[hex_chunk(text)]},
        {"status":200, "chunks":[hex_chunk(COMPLETED_SSE)]}
    ]});
    let (url, count, _server) = serve_stream_case(&script).await;
    let (model, context) = fixture(url);
    let (options, observed) = recording_header("retry-after");
    let result = new_api()
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert_eq!(
        observed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[0]
            .as_deref(),
        Some(header),
        "hook must observe the original Retry-After"
    );
    (result, count.load(Ordering::SeqCst))
}

#[tokio::test]
async fn google_interactions_error_limits() {
    let padding = " ".repeat(70_000);
    for (body, expected) in [
        (format!("{padding}denied{padding}"), "500 denied"),
        (
            format!(r#"{{"error":{{"message":"denied"}},"noise":"{padding}"}}"#),
            "500 denied",
        ),
        (
            format!(
                r#"{{"error":{{"message":"{}"}}}}"#,
                "\\u0078".repeat(65_537)
            ),
            "500 response body exceeded 65536 bytes",
        ),
        (format!("{padding}{{not json{padding}"), "500 {not json"),
    ] {
        let (result, requests) = run_wiremock_once(500, &body, None, None).await;
        assert_eq!(requests.len(), 1, "display budget must not trigger a retry");
        assert_eq!(
            result.error_message.as_deref(),
            Some(expected),
            "selected text"
        );
    }
    let late = format!("{} reached today's plan limit", "x".repeat(70_000));
    let nested = format!("{}0{}", "[".repeat(513), "]".repeat(513));
    for (body, expected) in [
        (
            format!(r#"{{"error":{{"message":"{late}"}}}}"#),
            "429 response body exceeded 65536 bytes Learn more: https://ai.dev/connect",
        ),
        (nested, "Google error response exceeded parser limits"),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after-ms", "1")
                    .set_body_string(body),
            )
            .expect(1)
            .mount(&server)
            .await;
        let (model, context) = fixture(server.uri());
        let mut options = token_options("test");
        options.base.max_retries = Some(1);
        let result = new_api()
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(
            result.error_message.as_deref(),
            Some(expected),
            "non-retryable denial"
        );
        assert!(
            !ovo_ai::retry::is_retryable_assistant_error(&result),
            "withholding must not enable an agent-level retry"
        );
    }
}

async fn send_error_prefix(
    listener: &tokio::net::TcpListener,
    length: usize,
) -> tokio::net::TcpStream {
    let (mut socket, _) = listener
        .accept()
        .await
        .unwrap_or_else(|e| panic!("accept: {e}"));
    read_request(&mut socket).await;
    let response = format!(
        "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nRetry-After: 30\r\nContent-Length: {length}\r\n\r\npartial"
    );
    socket
        .write_all(response.as_bytes())
        .await
        .unwrap_or_else(|e| panic!("write: {e}"));
    socket
}

#[tokio::test]
async fn google_interactions_truncated_http_error() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"));
    let (model, context) = fixture(format!("http://{address}"));
    let mut options = token_options("test");
    options.base.max_retries = Some(1);
    let mut stream = new_api().stream_with(&model, normalize_context(&context), options);
    drop(send_error_prefix(&listener, 100).await);
    tokio::select! {
        retry = listener.accept() => panic!("retried an incomplete error: {retry:?}"),
        first = stream.next() => assert!(matches!(first, Some(AssistantMessageEvent::Error { .. })), "one error"),
    }
    assert!(stream.next().await.is_none(), "only one terminal");
    assert_eq!(
        stream.result().await.error_message.as_deref(),
        Some("Failed to read Google error response"),
        "no partial body"
    );
}

/// Replays every generated response vector through the public stream API.
#[tokio::test]
async fn google_interactions_replays_upstream_events() {
    let cases = STREAMS["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("missing stream vectors"));
    assert!(
        cases.len() >= 165,
        "original, selection, grammar, delay, usage, partial and conversion cases"
    );
    for case in cases {
        check_stream_case(case).await;
    }
}
