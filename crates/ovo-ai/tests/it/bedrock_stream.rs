//! Replays the Bedrock binary `EventStream` vectors through the bearer transport.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use aws_smithy_eventstream::frame::write_message_to;
use aws_smithy_types::event_stream::{Header, HeaderValue, Message as EventMessage};
use base64::Engine as _;
use futures::StreamExt;
use ovo_ai::api::bedrock_converse_stream::{BedrockConverseStreamApi, BedrockOptions};
use ovo_ai::auth::MapEnv;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream, ErrorReason};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::{AssistantContentBlock, StopReason};
use ovo_ai::types::context::Context;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Map as JsonMap, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::time::timeout;

#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedRequest {
    path: String,
    method: String,
    headers: HashMap<String, String>,
    body: String,
}

struct ServedCase {
    uri: String,
    captured: Arc<Mutex<Option<CapturedRequest>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<CapturedRequest> {
    let mut received = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        if let Some(head_end) = received.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&received[..head_end]).into_owned();
            let mut lines = head.split("\r\n");
            let mut request_line = lines.next().unwrap_or_default().split_whitespace();
            let method = request_line.next().unwrap_or_default().to_owned();
            let path = request_line.next().unwrap_or_default().to_owned();
            let mut headers = HashMap::new();
            let mut content_length = 0_usize;
            for line in lines {
                let Some((header_name, value)) = line.split_once(':') else {
                    continue;
                };
                let lower_name = header_name.to_ascii_lowercase();
                let value = value.trim().to_owned();
                if lower_name == "content-length" {
                    content_length = value.parse().unwrap_or(0);
                }
                headers.insert(lower_name, value);
            }
            let body_start = head_end + 4;
            if received.len() >= body_start + content_length {
                let body =
                    String::from_utf8_lossy(&received[body_start..body_start + content_length])
                        .into_owned();
                return Some(CapturedRequest {
                    path,
                    method,
                    headers,
                    body,
                });
            }
        }
        let read = socket.read(&mut buffer).await.ok()?;
        if read == 0 {
            return None;
        }
        received.extend_from_slice(&buffer[..read]);
    }
}

/// Serve the vector chunks as real HTTP/1.1 chunks after capturing the one request.
async fn serve_case(case: &Value) -> ServedCase {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind: {error}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("addr: {error}"))
        .port();
    let captured = Arc::new(Mutex::new(None));
    let task_captured = Arc::clone(&captured);
    let status = case["status"].as_u64().unwrap_or(200);
    let name = case["name"].as_str().unwrap_or("case").to_owned();
    let chunks = case["chunks"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|chunk| {
            base64::engine::general_purpose::STANDARD
                .decode(chunk.as_str().unwrap_or_default())
                .unwrap_or_else(|error| panic!("vector chunk base64: {error}"))
        })
        .collect::<Vec<_>>();
    let content_type = case["contentType"].as_str().map_or_else(
        || {
            if status == 200 {
                "application/vnd.amazon.eventstream".to_owned()
            } else {
                "application/json".to_owned()
            }
        },
        str::to_owned,
    );
    let location = case["location"].as_str().map(str::to_owned);
    let omit_request_id = case["omitRequestId"].as_bool() == Some(true);
    let response_headers = case["headers"].as_object().map_or_default(|headers| {
        headers
            .iter()
            .filter_map(|(header_name, value)| {
                value
                    .as_str()
                    .map(|value| format!("{header_name}: {value}\r\n"))
            })
            .collect::<String>()
    });
    let hold_after_write = case["holdAfterWrite"].as_bool() == Some(true);
    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let Some(request) = read_request(&mut socket).await else {
            return;
        };
        *lock(&task_captured) = Some(request);
        let content_type = content_type.as_str();
        let location_header = location
            .as_deref()
            .map_or_else(String::new, |target| format!("location: {target}\r\n"));
        let request_id_header = if omit_request_id {
            String::new()
        } else {
            format!("x-amzn-requestid: rid-{name}\r\n")
        };
        let head = format!(
            "HTTP/1.1 {status} Status\r\ncontent-type: {content_type}\r\n{request_id_header}{location_header}{response_headers}transfer-encoding: chunked\r\nconnection: close\r\n\r\n"
        );
        if socket.write_all(head.as_bytes()).await.is_err() {
            return;
        }
        for chunk in chunks {
            let part = format!("{:x}\r\n", chunk.len());
            if socket.write_all(part.as_bytes()).await.is_err()
                || socket.write_all(&chunk).await.is_err()
                || socket.write_all(b"\r\n").await.is_err()
            {
                return;
            }
        }
        if hold_after_write {
            let mut ignored = [0_u8; 256];
            while matches!(socket.read(&mut ignored).await, Ok(read) if read > 0) {}
            return;
        }
        socket.write_all(b"0\r\n\r\n").await.ok();
    });
    ServedCase {
        uri: format!("http://127.0.0.1:{port}"),
        captured,
    }
}

fn headers_overlay() -> JsonMap<String, Value> {
    let mut headers = JsonMap::new();
    headers.insert("x-custom".into(), Value::from("vector"));
    headers.insert(
        "authorization".into(),
        Value::from("Bearer caller-must-not-win"),
    );
    headers.insert("x-amz-date".into(), Value::from("caller-must-not-win"));
    headers
}

fn base_options(case: &Value) -> StreamOptions {
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(
        "synthetic-bedrock-key".to_owned(),
    ));
    let mut env = JsonMap::new();
    env.insert("AWS_BEDROCK_FORCE_HTTP1".into(), Value::from("1"));
    options.env = Some(env);
    options.headers = Some(headers_overlay());
    if case["abort"].as_str() == Some("before") {
        let signal = tokio_util::sync::CancellationToken::new();
        signal.cancel();
        options.signal = Some(signal);
    }
    options
}

fn recorded_event(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
    match event {
        AssistantMessageEvent::ToolcallStart { content_index }
        | AssistantMessageEvent::ToolcallDelta { content_index, .. }
        | AssistantMessageEvent::ToolcallEnd { content_index, .. } => {
            let mut value: Value = ovo_ai::json::to_string(event)
                .and_then(|text| ovo_ai::json::from_str(&text))
                .unwrap_or_else(|error| panic!("event: {error}"));
            let block = super::support::recorded_partial(partial)
                .get("content")
                .and_then(Value::as_array)
                .and_then(|content| content.get(*content_index))
                .cloned()
                .unwrap_or(Value::Null);
            if let Some(fields) = value.as_object_mut() {
                fields.shift_remove("partial");
                fields.insert("block".into(), block);
            }
            value
        }
        _ => super::support::recorded(event, partial),
    }
}

fn engine_error_case(name: &str) -> bool {
    matches!(
        name,
        "malformed-json" | "denied-text" | "truncated-frame" | "bad-crc"
    )
}

fn message_value(message: AssistantMessage) -> Value {
    let message = Message::Assistant(Box::new(message));
    let mut value: Value = ovo_ai::json::to_string(&message)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|error| panic!("message: {error}"));
    if let Some(object) = value.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
    }
    if let Some(Value::Array(diagnostics)) = value.get_mut("diagnostics") {
        for diagnostic in diagnostics {
            if let Some(object) = diagnostic.as_object_mut() {
                object.shift_remove("timestamp");
            }
        }
    }
    value
}

fn compare_requests(case: &Value, captured: Option<CapturedRequest>) {
    let expected = case["requests"].as_array().cloned().unwrap_or_default();
    match expected.first() {
        None => {
            assert!(captured.is_none(), "unexpected request: {captured:?}");
        }
        Some(expected) => {
            let captured = captured.unwrap_or_else(|| panic!("missing captured request"));
            assert_eq!(
                captured.method,
                expected["method"].as_str().unwrap_or_default(),
                "request method"
            );
            assert_eq!(
                captured.path,
                expected["path"].as_str().unwrap_or_default(),
                "request path"
            );
            assert_eq!(
                captured.body,
                expected["body"].as_str().unwrap_or_default(),
                "request body"
            );
            let expected_token = if case["simple"].as_bool() == Some(true) {
                "synthetic-bedrock-key"
            } else {
                "synthetic-bedrock-token"
            };
            assert_eq!(
                captured.headers.get("authorization"),
                Some(&format!("Bearer {expected_token}")),
                "caller authorization must not replace the resolved bearer"
            );
            let mut selected = JsonMap::new();
            for name in ["authorization", "content-type", "x-custom", "x-amz-date"] {
                if let Some(value) = captured.headers.get(name) {
                    let value = if name == "authorization" {
                        "<redacted>"
                    } else {
                        value
                    };
                    selected.insert(name.into(), Value::from(value));
                }
            }
            assert!(
                js_value_eq(&Value::Object(selected.clone()), &expected["headers"]),
                "headers\n got: {selected:?}\nwant: {}",
                expected["headers"]
            );
        }
    }
}

async fn run_case(vectors: &Value, case: &Value) {
    let name = case["name"].as_str().unwrap_or("?");
    let served = serve_case(case).await;
    let mut model: Model = serde_json::from_value(vectors["model"].clone())
        .unwrap_or_else(|error| panic!("model: {error}"));
    model.base_url = served.uri;
    if case["trailingSlash"] == true {
        model.base_url.push('/');
    }
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|error| panic!("context: {error}"));
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::default());
    let api = BedrockConverseStreamApi::new(http, env);
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    let mut options = base_options(case);
    {
        let captured = Arc::clone(&responses);
        options.on_response = Some(Arc::new(move |metadata, _model| {
            let captured = Arc::clone(&captured);
            let status = metadata.status;
            let request_id = metadata
                .headers
                .get("x-amzn-requestid")
                .cloned()
                .unwrap_or(Value::Null);
            Box::pin(async move {
                lock(&captured).push(json!([status, request_id]));
            })
        }));
    }
    {
        let captured = Arc::clone(&provider_events);
        options.on_provider_stream_event = Some(Arc::new(move |data, _model| {
            let captured = Arc::clone(&captured);
            let data = data.clone();
            Box::pin(async move {
                lock(&captured).push(data);
            })
        }));
    }
    let transcript = normalize_context(&context);
    let mut stream = if case["simple"].as_bool() == Some(true) {
        let mut simple = SimpleStreamOptions::default();
        simple.base = options;
        simple.reasoning = Some(ThinkingLevel::High);
        api.stream_simple(&model, transcript, simple)
    } else {
        let mut bedrock = BedrockOptions::default();
        bedrock.base = options;
        bedrock.bearer_token = Some(secrecy::SecretString::from(
            "synthetic-bedrock-token".to_owned(),
        ));
        api.stream_with(&model, transcript, bedrock)
    };
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(recorded_event(&event, stream.partial()));
    }
    let mut message = message_value(stream.result().await);
    let mut expected_message = case["message"].clone();
    if engine_error_case(name) {
        for value in [&mut message, &mut expected_message] {
            if let Some(object) = value.as_object_mut() {
                let present = object
                    .get("errorMessage")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty());
                assert!(present, "{name}: missing terminal errorMessage: {object:?}");
                object.insert("errorMessage".into(), Value::from("<engine-error-text>"));
            }
        }
    }
    assert!(
        js_value_eq(&Value::Array(events.clone()), &case["events"]),
        "{name}: events\n got: {}\nwant: {}",
        Value::Array(events),
        case["events"]
    );
    let responses = lock(&responses).clone();
    assert!(
        js_value_eq(&Value::Array(responses.clone()), &case["responses"]),
        "{name}: responses\n got: {}\nwant: {}",
        Value::Array(responses),
        case["responses"]
    );
    let provider_events = lock(&provider_events).clone();
    assert!(
        js_value_eq(
            &Value::Array(provider_events.clone()),
            &case["providerEvents"]
        ),
        "{name}: providerEvents\n got: {}\nwant: {}",
        Value::Array(provider_events),
        case["providerEvents"]
    );
    assert!(
        js_value_eq(&message, &expected_message),
        "{name}: message\n got: {message}\nwant: {expected_message}"
    );
    let captured = lock(&served.captured).clone();
    compare_requests(case, captured);
}

fn vector_case<'a>(vectors: &'a Value, name: &str) -> &'a Value {
    vectors["cases"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .find(|case| case["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("missing vector case {name}"))
}

fn test_model(vectors: &Value, uri: String) -> Model {
    let mut model: Model = serde_json::from_value(vectors["model"].clone())
        .unwrap_or_else(|error| panic!("model: {error}"));
    model.base_url = uri;
    model
}

fn test_transcript(vectors: &Value) -> ovo_ai::transcript::TranscriptContext {
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|error| panic!("context: {error}"));
    normalize_context(&context)
}

fn map_env(pairs: &[(&str, &str)]) -> MapEnv {
    MapEnv::new(
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
    )
}

fn test_api(ambient: MapEnv) -> BedrockConverseStreamApi {
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(ambient);
    BedrockConverseStreamApi::new(http, env)
}

async fn run_transport(
    vectors: &Value,
    case: &Value,
    options: StreamOptions,
    bearer: Option<&str>,
    ambient: MapEnv,
) -> (AssistantMessage, Option<CapturedRequest>) {
    let served = serve_case(case).await;
    let model = test_model(vectors, served.uri);
    let api = test_api(ambient);
    let mut bedrock = BedrockOptions::default();
    bedrock.base = options;
    bedrock.bearer_token = bearer.map(|token| secrecy::SecretString::from(token.to_owned()));
    let mut stream = api.stream_with(&model, test_transcript(vectors), bedrock);
    let mut terminals = 0;
    while let Some(event) = stream.next().await {
        if matches!(
            event,
            AssistantMessageEvent::Error { .. } | AssistantMessageEvent::Done { .. }
        ) {
            terminals += 1;
        }
    }
    assert_eq!(terminals, 1, "expected a single terminal event");
    let message = stream.result().await;
    let captured = lock(&served.captured).clone();
    (message, captured)
}

fn transport_options(api_key: Option<&str>, scoped_token: Option<&str>) -> StreamOptions {
    let mut options = StreamOptions::default();
    options.api_key = api_key.map(|key| secrecy::SecretString::from(key.to_owned()));
    let mut env = JsonMap::new();
    env.insert("AWS_BEDROCK_FORCE_HTTP1".into(), Value::from("1"));
    if let Some(token) = scoped_token {
        env.insert("AWS_BEARER_TOKEN_BEDROCK".into(), Value::from(token));
    }
    options.env = Some(env);
    options
}

async fn authorization_capture(
    vectors: &Value,
    explicit: Option<&str>,
    api_key: Option<&str>,
    scoped: Option<&str>,
    ambient: MapEnv,
) -> Option<CapturedRequest> {
    let simple = vector_case(vectors, "simple");
    let options = transport_options(api_key, scoped);
    let (message, captured) = run_transport(vectors, simple, options, explicit, ambient).await;
    assert_eq!(
        message.stop_reason,
        StopReason::Stop,
        "transport vector must complete"
    );
    captured
}

fn bytes_case(name: &str, bytes: &[u8], status: u64) -> Value {
    json!({
        "name": name,
        "status": status,
        "chunks": [base64::engine::general_purpose::STANDARD.encode(bytes)],
    })
}

pub(super) fn event_frame(event_type: &str, payload: &str) -> Vec<u8> {
    let message = EventMessage::new(payload.as_bytes().to_vec())
        .add_header(Header::new(
            ":message-type",
            HeaderValue::String("event".into()),
        ))
        .add_header(Header::new(
            ":event-type",
            HeaderValue::String(event_type.to_owned().into()),
        ))
        .add_header(Header::new(
            ":content-type",
            HeaderValue::String("application/json".into()),
        ));
    let mut frame = Vec::new();
    write_message_to(&message, &mut frame)
        .unwrap_or_else(|error| panic!("write {event_type} frame: {error}"));
    frame
}

fn frames_case(name: &str, frames: &[Vec<u8>]) -> Value {
    json!({
        "name": name,
        "status": 200,
        "chunks": frames
            .iter()
            .map(|frame| base64::engine::general_purpose::STANDARD.encode(frame))
            .collect::<Vec<_>>(),
    })
}

fn reasoning_frame(index: usize, member: &str, value: &str) -> Vec<u8> {
    event_frame(
        "contentBlockDelta",
        &json!({
            "contentBlockIndex":index, "delta":{"reasoningContent":{(member):value}}
        })
        .to_string(),
    )
}

pub(super) fn message_start_frame() -> Vec<u8> {
    event_frame("messageStart", r#"{"role":"assistant"}"#)
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_full_payload_is_publishable() {
    let start = r#"{"role":"assistant"}"#;
    let limit = 16 * 1024 * 1024;
    for size in [start.len(), limit] {
        let mut payload = String::with_capacity(size);
        payload.push_str(start);
        payload.extend(std::iter::repeat_n(' ', size - start.len()));
        let mut body = event_frame("messageStart", &payload);
        body.extend(event_frame("messageStop", r#"{"stopReason":"end_turn"}"#));
        let (message, _) = published(false, body, "unrelated-marker").await;
        assert_eq!(
            message.stop_reason,
            StopReason::Stop,
            "payload size {size}: {:?}",
            message.error_message
        );
        assert_eq!(message.raw_stop_reason.as_deref(), Some("end_turn"));
    }

    let mut oversized = String::with_capacity(limit + 1);
    oversized.push_str(start);
    oversized.extend(std::iter::repeat_n(' ', limit + 1 - start.len()));
    let mut body = event_frame("messageStart", &oversized);
    body.extend(event_frame("messageStop", r#"{"stopReason":"end_turn"}"#));
    let (message, _) = published(false, body, "unrelated-marker").await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert!(
        message
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("exceeds")),
        "over-limit error must name the limit: {:?}",
        message.error_message
    );
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_failed_admission_preserves_safe_prefix() {
    let limit = 16 * 1024 * 1024;
    for anthropic in [false, true] {
        let body = if anthropic {
            let second = r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"314159"}}"#;
            let sse_limit = limit - 128;
            let mut padded = String::with_capacity(sse_limit);
            padded.push_str(second);
            padded.extend(std::iter::repeat_n(' ', sse_limit - second.len()));
            let mut stream = sse(&[
                json!({"type":"message_start","message":{}}),
                json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"safe probe-"}}),
            ]);
            stream.extend_from_slice(b"event: content_block_delta\ndata: ");
            stream.extend_from_slice(padded.as_bytes());
            stream.extend_from_slice(b"\n\n");
            stream
        } else {
            let second = r#"{"contentBlockIndex":0,"delta":{"text":"314159"}}"#;
            let mut padded_second = String::with_capacity(limit);
            padded_second.push_str(second);
            padded_second.extend(std::iter::repeat_n(' ', limit - second.len()));
            let mut frames = message_start_frame();
            frames.extend(event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"text":"safe probe-"}}"#,
            ));
            frames.extend(event_frame("contentBlockDelta", &padded_second));
            frames
        };
        let (message, output) = published(anthropic, body, "probe-314159").await;
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "anthropic={anthropic}"
        );
        assert_eq!(
            message.error_message.as_deref(),
            Some("Provider delta lookahead limit exceeded"),
            "anthropic={anthropic}"
        );
        assert!(
            matches!(
                message.content.as_slice(),
                [AssistantContentBlock::Text(text)] if text.text == "safe <redacted>"
            ),
            "anthropic={anthropic}: safe prefix was lost on failed admission: {:?}",
            message.content
        );
        assert!(
            !output.contains("probe-"),
            "anthropic={anthropic}: leaked credential prefix"
        );
        assert!(
            !output.contains("314159"),
            "anthropic={anthropic}: leaked credential suffix"
        );
        assert!(
            output.contains("safe <redacted>"),
            "anthropic={anthropic}: expected safe <redacted> in published output"
        );
    }
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in cases
        .iter()
        .filter(|case| !matches!(case["name"].as_str(), Some("truncated-frame" | "bad-crc")))
    {
        run_case(&vectors, case).await;
    }
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_invalid_frames_fail_closed() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    for name in ["truncated-frame", "bad-crc"] {
        let case = cases
            .iter()
            .find(|case| case["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        run_case(&vectors, case).await;
    }
}

#[tokio::test]
async fn bedrock_bearer_resolution_order_and_missing_token() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    {
        let ambient = map_env(&[("AWS_BEARER_TOKEN_BEDROCK", "ambient-token")]);
        let captured = authorization_capture(
            &vectors,
            Some("explicit-token"),
            Some("api-key-token"),
            Some("scoped-token"),
            ambient,
        )
        .await
        .unwrap_or_else(|| panic!("missing explicit-token request"));
        assert!(
            captured.headers.get("authorization") == Some(&"Bearer explicit-token".to_owned()),
            "explicit bearer must win"
        );
    }

    {
        let ambient = map_env(&[("AWS_BEARER_TOKEN_BEDROCK", "ambient-token")]);
        let captured = authorization_capture(
            &vectors,
            None,
            Some("api-key-token"),
            Some("scoped-token"),
            ambient,
        )
        .await
        .unwrap_or_else(|| panic!("missing api-key request"));
        assert!(
            captured.headers.get("authorization") == Some(&"Bearer api-key-token".to_owned()),
            "resolved API key must beat the environment"
        );
    }

    {
        let ambient = map_env(&[("AWS_BEARER_TOKEN_BEDROCK", "ambient-token")]);
        let captured = authorization_capture(&vectors, None, None, Some("scoped-token"), ambient)
            .await
            .unwrap_or_else(|| panic!("missing scoped-token request"));
        assert!(
            captured.headers.get("authorization") == Some(&"Bearer scoped-token".to_owned()),
            "scoped AWS bearer must beat the ambient value"
        );
    }

    {
        let ambient = map_env(&[("AWS_BEARER_TOKEN_BEDROCK", "ambient-token")]);
        let captured = authorization_capture(&vectors, None, None, None, ambient)
            .await
            .unwrap_or_else(|| panic!("missing ambient-token request"));
        assert!(
            captured.headers.get("authorization") == Some(&"Bearer ambient-token".to_owned()),
            "ambient AWS bearer must be the fallback"
        );
    }

    {
        let captured = authorization_capture(
            &vectors,
            Some(""),
            Some("api-key-after-empty-explicit"),
            None,
            MapEnv::default(),
        )
        .await
        .unwrap_or_else(|| panic!("missing empty-explicit fallback request"));
        assert!(
            captured.headers.get("authorization")
                == Some(&"Bearer api-key-after-empty-explicit".to_owned()),
            "an empty explicit bearer must fall through like pi's truthy chain"
        );
    }

    let simple = vector_case(&vectors, "simple");
    let options = transport_options(None, None);
    let (message, missing_capture) =
        run_transport(&vectors, simple, options, None, MapEnv::default()).await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "missing bearer must be a terminal error"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Could not load credentials from any providers"),
        "missing bearer error"
    );
    assert!(
        missing_capture.is_none(),
        "missing bearer must not dispatch"
    );
}

#[tokio::test]
async fn bedrock_redirect_response_is_not_followed_with_credentials() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let simple = vector_case(&vectors, "simple");
    let target = serve_case(simple).await;
    let redirect_case = json!({
        "name": "redirect",
        "status": 307,
        "chunks": [],
        "location": target.uri,
    });
    let options = transport_options(None, None);
    let (message, redirect_captured) = run_transport(
        &vectors,
        &redirect_case,
        options,
        Some("redirect-secret"),
        MapEnv::default(),
    )
    .await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "a redirect response is an HTTP error in this transport"
    );
    assert!(
        redirect_captured.is_some_and(|request| request.headers.contains_key("authorization")),
        "the original request carries the bearer"
    );
    assert!(
        lock(&target.captured).is_none(),
        "the redirect target must not receive the bearer"
    );
}

#[tokio::test]
async fn bedrock_oversized_advertised_frame_fails_before_buffering() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let payload_limit = 16_u32 * 1024 * 1024;
    let headers_limit = 128_u32 * 1024;
    let total_limit = payload_limit + headers_limit + 16;
    let cases = [
        ("oversized-total", (total_limit + 1).to_be_bytes().to_vec()),
        ("oversized-payload", {
            let mut prelude = (payload_limit + 17).to_be_bytes().to_vec();
            prelude.extend(0_u32.to_be_bytes());
            prelude
        }),
        ("oversized-headers", {
            let mut prelude = (headers_limit + 17).to_be_bytes().to_vec();
            prelude.extend((headers_limit + 1).to_be_bytes());
            prelude
        }),
    ];
    for (name, bytes) in cases {
        let case = bytes_case(name, &bytes, 200);
        let options = transport_options(None, None);
        let (message, _) = run_transport(
            &vectors,
            &case,
            options,
            Some("frame-token"),
            MapEnv::default(),
        )
        .await;
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "{name} must fail the stream"
        );
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.contains("exceeds")),
            "{name} error must name the limit: {:?}",
            message.error_message
        );
    }
}

#[tokio::test]
async fn bedrock_error_text_never_contains_the_bearer() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let secret = "synthetic-bearer-secret";
    let body = format!(
        "{{\"__type\":\"com.amazonaws.bedrockruntime#ValidationException\",\"message\":\"token {secret} leaked\"}}"
    );
    let case = bytes_case("secret-error", body.as_bytes(), 400);
    let options = transport_options(None, None);
    let (message, _) =
        run_transport(&vectors, &case, options, Some(secret), MapEnv::default()).await;
    let error = message
        .error_message
        .as_deref()
        .unwrap_or_else(|| panic!("missing provider error"));
    assert!(
        error.starts_with("Validation error: "),
        "modeled HTTP error keeps its prefix: {error:?}"
    );
    assert!(
        !error.contains(secret),
        "provider error must not contain the bearer"
    );
    let diagnostic_text = message
        .diagnostics
        .as_ref()
        .map(|diagnostics| format!("{diagnostics:?}"));
    assert!(
        diagnostic_text
            .as_deref()
            .is_none_or(|text| !text.contains(secret)),
        "diagnostics must not contain the bearer"
    );
}

#[tokio::test]
async fn bedrock_content_before_message_start_fails_instead_of_panicking() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let simple = vector_case(&vectors, "simple");
    let body = simple["chunks"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|chunk| {
            base64::engine::general_purpose::STANDARD
                .decode(chunk.as_str().unwrap_or_default())
                .unwrap_or_else(|error| panic!("vector chunk base64: {error}"))
        })
        .collect::<Vec<_>>()
        .concat();
    let Some(prefix) = body.get(..4) else {
        panic!("simple vector is empty")
    };
    let Ok(prefix) = <&[u8; 4]>::try_from(prefix) else {
        panic!("simple vector prefix is short")
    };
    let first_frame_len = u32::from_be_bytes(*prefix) as usize;
    let Some(rest) = body.get(first_frame_len..) else {
        panic!("simple vector second frame is missing")
    };
    let Some(second_prefix) = rest.get(..4) else {
        panic!("simple vector second prefix is missing")
    };
    let Ok(second_prefix) = <&[u8; 4]>::try_from(second_prefix) else {
        panic!("simple vector second prefix is short")
    };
    let second_frame_len = u32::from_be_bytes(*second_prefix) as usize;
    let Some(delta_frame) = rest.get(..second_frame_len) else {
        panic!("simple vector second frame is incomplete")
    };
    let case = bytes_case("content-before-start", delta_frame, 200);
    let options = transport_options(None, None);
    let run = run_transport(
        &vectors,
        &case,
        options,
        Some("ordering-token"),
        MapEnv::default(),
    );
    let (message, _) = timeout(Duration::from_secs(15), run)
        .await
        .unwrap_or_else(|_| panic!("content before messageStart left the stream pending"));
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "content before messageStart must be a terminal malformed-wire error"
    );
    assert!(
        message.error_message.as_deref().is_some_and(|error| {
            error.contains("before messageStart")
                || error.contains("Malformed Bedrock event stream")
        }),
        "malformed ordering error: {:?}",
        message.error_message
    );
}

async fn aborted(mut stream: AssistantStream) -> AssistantMessage {
    timeout(Duration::from_secs(10), async {
        let mut terminals = Vec::new();
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::Error { reason, .. } => terminals.push(reason),
                AssistantMessageEvent::Done { .. } => {
                    panic!("unexpected success after cancellation")
                }
                _ => {}
            }
        }
        assert_eq!(terminals, [ErrorReason::Aborted], "expected one abort");
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Aborted, "cancelled stream");
        assert_eq!(
            message.error_message.as_deref(),
            Some("Request aborted"),
            "abort message"
        );
        assert!(
            message.diagnostics.is_none(),
            "abort must omit failure diagnostics"
        );
        message
    })
    .await
    .unwrap_or_else(|_| panic!("cancelled stream stalled"))
}

#[tokio::test]
async fn bedrock_cancel_pending_hooks() {
    enum Hook {
        Payload,
        Response,
        Provider,
    }
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let case = frames_case(
        "pending",
        &[
            message_start_frame(),
            reasoning_frame(0, "redactedContent", "YQ=="),
            reasoning_frame(0, "redactedContent", "Yg=="),
        ],
    );
    for hook in [Hook::Payload, Hook::Response, Hook::Provider] {
        let served = serve_case(&case).await;
        let model = test_model(&vectors, served.uri);
        let signal = tokio_util::sync::CancellationToken::new();
        let mut options = transport_options(Some("pending"), None);
        options.signal = Some(signal.clone());
        let entered = Arc::new(tokio::sync::Notify::new());
        let ready = Arc::clone(&entered);
        match hook {
            Hook::Payload => {
                options.on_payload = Some(Arc::new(move |_, _| {
                    ready.notify_one();
                    Box::pin(std::future::pending())
                }));
            }
            Hook::Response => {
                options.on_response = Some(Arc::new(move |_, _| {
                    ready.notify_one();
                    Box::pin(std::future::pending())
                }));
            }
            Hook::Provider => {
                options.on_provider_stream_event = Some(Arc::new(move |event, _| {
                    if event.pointer("/contentBlockDelta/delta/reasoningContent/redactedContent")
                        == Some(&json!("Yg=="))
                    {
                        ready.notify_one();
                        Box::pin(std::future::pending())
                    } else {
                        Box::pin(std::future::ready(()))
                    }
                }));
            }
        }
        let stream = test_api(MapEnv::default()).stream(&model, test_transcript(&vectors), options);
        timeout(Duration::from_secs(10), entered.notified())
            .await
            .unwrap_or_else(|_| panic!("hook never entered"));
        signal.cancel();
        let message = aborted(stream).await;
        assert_eq!(
            lock(&served.captured).is_some(),
            !matches!(hook, Hook::Payload)
        );
        if matches!(hook, Hook::Provider) {
            assert_eq!(
                json!(message.content),
                json!([{"type":"thinking", "thinking":"[Reasoning redacted]", "redacted":true, "thinkingSignature":"YQ=="}])
            );
        } else {
            assert_eq!(message.content, []);
        }
    }
}

#[tokio::test]
async fn bedrock_cancel_midstream_ends_owned_response() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let mut case = frames_case("cancel-midstream", &[message_start_frame()]);
    case["holdAfterWrite"] = Value::from(true);
    let served = serve_case(&case).await;
    let model = test_model(&vectors, served.uri);
    let signal = tokio_util::sync::CancellationToken::new();
    let mut options = transport_options(None, None);
    options.signal = Some(signal.clone());
    let mut bedrock = BedrockOptions::default();
    bedrock.base = options;
    bedrock.bearer_token = Some(secrecy::SecretString::from("cancel-token".to_owned()));
    let api = test_api(MapEnv::default());
    let mut stream = api.stream_with(&model, test_transcript(&vectors), bedrock);
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Start)
    ));
    signal.cancel();
    assert_eq!(aborted(stream).await.content, []);
}

#[tokio::test]
async fn bedrock_non_json_error_surfaces_status_body_and_retention_hint() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let body = "  data retention mode default is not available  ";
    let case = bytes_case("non-json-retention", body.as_bytes(), 403);
    let options = transport_options(None, None);
    let (message, _) = run_transport(
        &vectors,
        &case,
        options,
        Some("non-json-token"),
        MapEnv::default(),
    )
    .await;
    assert_eq!(
        message.error_message.as_deref(),
        Some(
            "403: data retention mode default is not available See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html for supported data retention modes."
        ),
        "non-JSON HTTP error formatting"
    );
}

#[tokio::test]
async fn bedrock_offline_failure_is_terminal_and_redacted() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("bind offline probe: {error}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("offline probe addr: {error}"))
        .port();
    drop(listener);
    let model = test_model(&vectors, format!("http://127.0.0.1:{port}"));
    let secret = "offline-bearer-secret";
    let mut options = transport_options(None, None);
    options.signal = None;
    let mut bedrock = BedrockOptions::default();
    bedrock.base = options;
    bedrock.bearer_token = Some(secrecy::SecretString::from(secret.to_owned()));
    let api = test_api(MapEnv::default());
    let mut stream = api.stream_with(&model, test_transcript(&vectors), bedrock);
    while stream.next().await.is_some() {}
    let message = stream.result().await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "connection failure must be terminal"
    );
    let error = message
        .error_message
        .as_deref()
        .unwrap_or_else(|| panic!("missing offline error"));
    assert!(!error.is_empty(), "offline error text is present");
    assert!(
        !error.contains(secret),
        "offline error must not contain the bearer"
    );
}

fn malformed_fields() -> Vec<(&'static str, Vec<u8>, &'static str)> {
    vec![
        (
            "object-text",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"text":{"bad":true}}}"#,
            ),
            "delta.text",
        ),
        (
            "duplicate-open-index",
            event_frame(
                "contentBlockStart",
                r#"{"contentBlockIndex":2,"start":{"toolUse":{"toolUseId":"new","name":"read"}}}"#,
            ),
            "already open",
        ),
        (
            "invalid-tool-start",
            event_frame(
                "contentBlockStart",
                r#"{"contentBlockIndex":1,"start":{"toolUse":{"name":null}}}"#,
            ),
            "toolUse.name",
        ),
        (
            "invalid-metrics",
            event_frame("metadata", r#"{"metrics":{"latencyMs":"42"}}"#),
            "metrics",
        ),
        (
            "tagged-invalid-metrics",
            event_frame(
                "metadata",
                r#"{"__type":"Metadata","metrics":{"__type":"Metrics","latencyMs":"42"}}"#,
            ),
            "metrics",
        ),
        (
            "input-assessment-list",
            event_frame(
                "metadata",
                r#"{"trace":{"guardrail":{"inputAssessment":{"one":[{}]}}}}"#,
            ),
            "metadata.trace",
        ),
        (
            "output-assessment-object",
            event_frame(
                "metadata",
                r#"{"trace":{"guardrail":{"outputAssessments":{"one":{}}}}}"#,
            ),
            "metadata.trace",
        ),
        (
            "invalid-citation",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"citation":{"title":5}}}"#,
            ),
            "citation",
        ),
        (
            "multiple-deltas",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"citation":{},"text":"x"}}"#,
            ),
            "union member",
        ),
        (
            "multiple-tagged-deltas",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"citation":{},"text":"x","__type":"Future"}}"#,
            ),
            "union member",
        ),
        (
            "bad-alphabet",
            reasoning_frame(0, "redactedContent", "A!=="),
            "padded base64",
        ),
        (
            "bad-padding",
            reasoning_frame(0, "redactedContent", "A==="),
            "padded base64",
        ),
        (
            "unpadded-redacted",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"redactedContent":"AA"}}}"#,
            ),
            "padded base64",
        ),
        (
            "whitespace-redacted",
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"redactedContent":"AA\n=="}}}"#,
            ),
            "padded base64",
        ),
    ]
}

#[tokio::test]
async fn bedrock_malformed_modeled_fields_fail_closed() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    for (name, malformed, expected) in malformed_fields() {
        let frames = vec![
            message_start_frame(),
            reasoning_frame(2, "signature", "accepted"),
            malformed,
            event_frame(
                "contentBlockDelta",
                r#"{"contentBlockIndex":1,"delta":{"text":"after"}}"#,
            ),
            event_frame("contentBlockStop", r#"{"contentBlockIndex":1}"#),
            event_frame("messageStop", r#"{"stopReason":"end_turn"}"#),
        ];
        let case = frames_case(name, &frames);
        let hooks = Arc::new(Mutex::new(0));
        let count = Arc::clone(&hooks);
        let mut options = transport_options(None, None);
        options.on_provider_stream_event = Some(Arc::new(move |_, _| {
            *lock(&count) += 1;
            Box::pin(async {})
        }));
        let (message, _) = run_transport(
            &vectors,
            &case,
            options,
            Some("malformed-field-token"),
            MapEnv::default(),
        )
        .await;
        // A duplicate start is well-formed on the wire and rejected by the fold.
        let expected_hooks = if name == "duplicate-open-index" { 3 } else { 2 };
        assert_eq!(*lock(&hooks), expected_hooks, "{name} hook count");
        assert!(
            matches!(message.content.as_slice(), [AssistantContentBlock::Thinking(block)] if block.thinking_signature.as_deref() == Some("accepted")),
            "{name} lost the accepted block or folded a rejected event"
        );
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "{name} must fail closed"
        );
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.contains(expected)),
            "{name} error must name the malformed field: {:?}",
            message.error_message
        );
    }
}

#[tokio::test]
async fn bedrock_usage_wire_numbers_are_validated_before_cost() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let cases = [
        (
            "nonnumeric-cache-detail",
            r#"{"usage":{"inputTokens":3,"outputTokens":2,"cacheDetails":[{"ttl":"1h","inputTokens":"2"}]}}"#,
            "cacheDetails.inputTokens",
        ),
        (
            "overflowing-billed-input",
            r#"{"usage":{"inputTokens":18446744073709551615,"outputTokens":0,"cacheReadInputTokens":1}}"#,
            "billed input token count overflows",
        ),
    ];
    for (name, usage, expected) in cases {
        let frames = vec![
            message_start_frame(),
            event_frame("messageStop", r#"{"stopReason":"end_turn"}"#),
            event_frame("metadata", usage),
        ];
        let case = frames_case(name, &frames);
        let (message, _) = run_transport(
            &vectors,
            &case,
            transport_options(None, None),
            Some("usage-validation-token"),
            MapEnv::default(),
        )
        .await;
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "{name} must fail closed"
        );
        assert!(
            message
                .error_message
                .as_deref()
                .is_some_and(|error| error.contains(expected)),
            "{name} error must name the invalid count: {:?}",
            message.error_message
        );
    }
}

#[tokio::test]
async fn bedrock_secret_echoes_are_redacted_from_the_whole_message() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let bearer = "stop-echo-bearer-secret";
    let frames = vec![
        message_start_frame(),
        event_frame(
            "messageStop",
            &format!(r#"{{"stopReason":"gateway echoed {bearer}"}}"#),
        ),
    ];
    let stop_case = frames_case("secret-stop-reason", &frames);
    let (stop_message, _) = run_transport(
        &vectors,
        &stop_case,
        transport_options(None, None),
        Some(bearer),
        MapEnv::default(),
    )
    .await;
    assert_eq!(stop_message.stop_reason, StopReason::Error);
    assert!(
        !format!("{stop_message:?}").contains(bearer),
        "the whole returned message must not contain the bearer"
    );
    assert_eq!(
        stop_message.raw_stop_reason.as_deref(),
        Some("gateway echoed <redacted>"),
        "raw provider metadata is redacted before publication"
    );

    for key in ["Api-Key", "X-aPi-kEy"] {
        let marker = format!("echo-{key}-marker");
        let token = format!("bearer-{key}-marker");
        let echo = format!("{marker} {token}");
        let mut denial = bytes_case(
            "denial",
            format!(r#"{{"message":"gateway {echo}"}}"#).as_bytes(),
            403,
        );
        denial["headers"] = json!({"x-amzn-errortype":format!("{marker}Exception")});
        let long = bytes_case(
            "truncated",
            format!("{}{echo}", "a".repeat(3992)).as_bytes(),
            400,
        );
        let stop = frames_case(
            "stop",
            &[
                message_start_frame(),
                event_frame(
                    "messageStop",
                    &format!(r#"{{"stopReason":"gateway {echo}"}}"#),
                ),
                event_frame(
                    "contentBlockDelta",
                    r#"{"contentBlockIndex":0,"delta":{"text":"visible"}}"#,
                ),
            ],
        );
        let exception =
            EventMessage::new(format!(r#"{{"message":"gateway {echo}"}}"#).into_bytes())
                .add_header(Header::new(
                    ":message-type",
                    HeaderValue::String("exception".into()),
                ))
                .add_header(Header::new(
                    ":exception-type",
                    HeaderValue::String("validationException".into()),
                ));
        let mut bytes = message_start_frame();
        write_message_to(&exception, &mut bytes).unwrap_or_else(|error| panic!("{error}"));
        for mut case in [denial, long, stop, bytes_case("exception", &bytes, 200)] {
            case["name"] = json!(echo);
            let served = serve_case(&case).await;
            let model = test_model(&vectors, served.uri);
            let mut options = transport_options(Some(&token), None);
            options.headers = Some(JsonMap::from_iter([(key.to_owned(), json!(marker))]));
            let mut stream =
                test_api(MapEnv::default()).stream(&model, test_transcript(&vectors), options);
            let clean = |text: &str| {
                assert!(
                    !text.contains(&marker)
                        && !text.contains(&token)
                        && !text.contains("echo-Api")
                        && !text.contains("echo-X-a"),
                    "leaked {key}"
                );
            };
            let mut errors = 0;
            while let Some(event) = stream.next().await {
                clean(&format!(
                    "{event:?} {:?} {}",
                    stream.partial(),
                    json!(stream.partial())
                ));
                if matches!(event, AssistantMessageEvent::Error { .. }) {
                    errors += 1;
                }
            }
            let message = stream.result().await;
            clean(&format!("{message:?} {}", json!(message)));
            assert_eq!(errors, 1);
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .as_deref()
                    .is_some_and(|text| text.contains("<redact"))
            );
            assert!(message.diagnostics.is_some());
            let request = lock(&served.captured).take();
            let headers = request.unwrap_or_else(|| panic!("missing request")).headers;
            assert_eq!(headers.get(&key.to_lowercase()), Some(&marker));
            assert_eq!(
                headers.get("authorization"),
                Some(&format!("Bearer {token}"))
            );
        }
    }
}

#[tokio::test]
async fn bedrock_cancel_after_redacted_placeholder_keeps_private_signature() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let frames = vec![
        message_start_frame(),
        event_frame(
            "contentBlockDelta",
            r#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"think"}}}"#,
        ),
        event_frame(
            "contentBlockDelta",
            r#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"redactedContent":"AAECAwQF"}}}"#,
        ),
    ];
    let mut case = frames_case("cancel-redacted", &frames);
    case["holdAfterWrite"] = Value::from(true);
    let served = serve_case(&case).await;
    let model = test_model(&vectors, served.uri);
    let signal = tokio_util::sync::CancellationToken::new();
    let mut options = transport_options(None, None);
    options.signal = Some(signal.clone());
    let mut bedrock = BedrockOptions::default();
    bedrock.base = options;
    bedrock.bearer_token = Some(secrecy::SecretString::from(
        "cancel-redacted-token".to_owned(),
    ));
    let api = test_api(MapEnv::default());
    let mut stream = api.stream_with(&model, test_transcript(&vectors), bedrock);
    loop {
        let Some(event) = stream.next().await else {
            panic!("missing placeholder")
        };
        if matches!(event, AssistantMessageEvent::ThinkingDelta { delta, .. } if delta == "[Reasoning redacted]")
        {
            break;
        }
    }
    signal.cancel();
    let message = aborted(stream).await;
    let Some(AssistantContentBlock::Thinking(block)) = message.content.first() else {
        panic!("cancelled redacted stream lost its thinking block")
    };
    assert_eq!(block.thinking, "think[Reasoning redacted]");
    assert_eq!(block.thinking_signature.as_deref(), Some("AAECAwQF"));
    assert_eq!(block.redacted, Some(true));
}

#[tokio::test]
async fn bedrock_thinking_fragment_partitions() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let signed = "abcd".repeat(256);
    let opaque = "efgh".repeat(256);
    for (width, reverse) in [(1024, false), (17, true), (1, false), (1, true)] {
        let mut frames = vec![message_start_frame(), reasoning_frame(2, "text", "open")];
        for (signed_part, opaque_part) in signed
            .as_bytes()
            .chunks(width)
            .zip(opaque.as_bytes().chunks(width))
        {
            let signed_frame = reasoning_frame(
                0,
                "signature",
                std::str::from_utf8(signed_part).unwrap_or_else(|_| panic!("ASCII")),
            );
            let opaque_frame = reasoning_frame(
                1,
                "redactedContent",
                &base64::engine::general_purpose::STANDARD.encode(opaque_part),
            );
            if reverse && frames.len() > 2 {
                frames.extend([opaque_frame, signed_frame]);
            } else {
                frames.extend([signed_frame, opaque_frame]);
            }
        }
        frames.push(event_frame(
            "contentBlockStop",
            r#"{"contentBlockIndex":1}"#,
        ));
        frames.push(event_frame("messageStop", r#"{"stopReason":"end_turn"}"#));
        let served = serve_case(&frames_case("partition", &frames)).await;
        let model = test_model(&vectors, served.uri);
        let mut stream = test_api(MapEnv::default()).stream(
            &model,
            test_transcript(&vectors),
            transport_options(Some("partitions"), None),
        );
        let mut ends = 0;
        let mut placeholders = 0;
        while let Some(event) = stream.next().await {
            match &event {
                AssistantMessageEvent::ThinkingEnd { .. } => ends += 1,
                AssistantMessageEvent::ThinkingDelta { delta, .. }
                    if delta == "[Reasoning redacted]" =>
                {
                    placeholders += 1;
                }
                _ => {}
            }
            if !matches!(event, AssistantMessageEvent::Done { .. })
                && let Some(AssistantContentBlock::Thinking(block)) =
                    stream.partial().content.get(1)
            {
                assert!(
                    block.thinking_signature.is_none(),
                    "private fragments must not be republished"
                );
            }
        }
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Stop);
        assert_eq!((ends, placeholders), (1, 1));
        assert_eq!(
            json!(message.content),
            json!([
                {"type":"thinking","thinking":"open","thinkingSignature":""},
                {"type":"thinking","thinking":"","thinkingSignature":signed},
                {"type":"thinking","thinking":"[Reasoning redacted]","thinkingSignature":base64::engine::general_purpose::STANDARD.encode(&opaque),"redacted":true}
            ])
        );
    }
}

#[tokio::test]
async fn bedrock_private_redacted_storage_and_open_indices_are_bounded() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let megabyte = base64::engine::general_purpose::STANDARD.encode(vec![7_u8; 1024 * 1024]);
    let one_byte = base64::engine::general_purpose::STANDARD.encode([7_u8]);
    let mut redacted_frames = vec![message_start_frame()];
    for _ in 0..16 {
        redacted_frames.push(reasoning_frame(0, "redactedContent", &megabyte));
    }
    redacted_frames.push(reasoning_frame(0, "redactedContent", &one_byte));
    let redacted_case = frames_case("redacted-storage-limit", &redacted_frames);
    let (redacted_message, _) = run_transport(
        &vectors,
        &redacted_case,
        transport_options(None, None),
        Some("redacted-limit-token"),
        MapEnv::default(),
    )
    .await;
    assert_eq!(redacted_message.stop_reason, StopReason::Error);
    assert!(
        redacted_message
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("retained redactedContent exceeds")),
        "aggregate redacted bytes must hit their limit: {:?}",
        redacted_message.error_message
    );

    let [AssistantContentBlock::Thinking(accepted)] = redacted_message.content.as_slice() else {
        panic!("accepted opaque block lost")
    };
    assert_eq!(
        accepted.thinking_signature.as_ref(),
        Some(&base64::engine::general_purpose::STANDARD.encode(vec![7_u8; 16 * 1024 * 1024]))
    );

    let mut mixed = vec![message_start_frame()];
    for _ in 0..8 {
        mixed.push(reasoning_frame(0, "signature", &"é".repeat(512 * 1024)));
    }
    mixed.push(reasoning_frame(0, "redactedContent", &megabyte));
    mixed.push(event_frame(
        "contentBlockStop",
        r#"{"contentBlockIndex":0}"#,
    ));
    for _ in 0..7 {
        mixed.push(reasoning_frame(1, "signature", &"s".repeat(1024 * 1024)));
    }
    for excess in [false, true] {
        if excess {
            mixed.push(reasoning_frame(1, "signature", "x"));
        }
        mixed.push(event_frame("messageStop", r#"{"stopReason":"end_turn"}"#));
        let (message, _) = run_transport(
            &vectors,
            &frames_case("mixed-budget", &mixed),
            transport_options(Some("mixed"), None),
            None,
            MapEnv::default(),
        )
        .await;
        mixed.pop();
        assert_eq!(
            message.stop_reason,
            if excess {
                StopReason::Error
            } else {
                StopReason::Stop
            }
        );
        let [
            AssistantContentBlock::Thinking(first),
            AssistantContentBlock::Thinking(last),
        ] = message.content.as_slice()
        else {
            panic!("accepted blocks lost")
        };
        assert_eq!(first.thinking_signature.as_ref(), Some(&megabyte));
        assert_eq!(
            last.thinking_signature.as_deref(),
            Some("s".repeat(7 * 1024 * 1024).as_str())
        );
    }

    let mut open_frames = vec![message_start_frame()];
    for index in 0..=1024 {
        open_frames.push(reasoning_frame(index, "text", "x"));
    }
    let open_case = frames_case("open-index-limit", &open_frames);
    let (open_message, _) = run_transport(
        &vectors,
        &open_case,
        transport_options(None, None),
        Some("open-limit-token"),
        MapEnv::default(),
    )
    .await;
    assert_eq!(open_message.stop_reason, StopReason::Error);
    assert_eq!(open_message.content.len(), 1024);
    assert!(
        open_message
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("more than 1024 open content blocks")),
        "distinct open indices must hit their limit: {:?}",
        open_message.error_message
    );
}

#[tokio::test]
async fn bedrock_stop_classification_uses_the_wire_reason_before_redaction() {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let frames = vec![
        message_start_frame(),
        event_frame("messageStop", r#"{"stopReason":"end_turn"}"#),
    ];
    let case = frames_case("secret-is-stop-reason", &frames);
    let (message, _) = run_transport(
        &vectors,
        &case,
        transport_options(None, None),
        Some("end_turn"),
        MapEnv::default(),
    )
    .await;
    assert_eq!(
        message.stop_reason,
        StopReason::Stop,
        "redaction must not reclassify a valid provider stop"
    );
    assert_eq!(message.raw_stop_reason.as_deref(), Some("<redacted>"));
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_strict_limit_retry() {
    use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};
    let traces = ovo_testkit::support::vector_cases("vectors/ai/bedrock-signing.json");
    let strict_traces: Vec<_> = traces.iter().filter(|t| t["strict"] == true).collect();
    assert_eq!(strict_traces.len(), 2);
    for trace in strict_traces {
        strict_command_retry(trace).await;
    }
    let vectors = vector("vectors/ai/bedrock-request.json");
    let mut case = vector_case(&vectors, "tools-strict-auto").clone();
    let mut required = case["context"]["tools"][0].clone();
    required["name"] = json!("required");
    required["constrainedSampling"]["strict"] = json!("require");
    case["context"]["tools"] = json!([case["context"]["tools"][0], required]);
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::method("POST"))
        .respond_with(|req: &Request| {
            let message = "Too many strict tools (21) echoed-session-key";
            let body = if req.url.path().ends_with("/messages") {
                json!({"error":{"type":"invalid_request_error","message":message}})
            } else {
                json!({"__type":"ValidationException","message":message})
            };
            ResponseTemplate::new(400).set_body_json(body)
        })
        .mount(&server)
        .await;
    let model = test_model(&case, server.uri());
    let mut other = case.clone();
    other["model"]["api"] = json!("anthropic-messages");
    other["model"]["provider"] = json!("anthropic");
    other["model"]["compat"] = json!({"supportsStrictTools":true});
    let anthropic_model = test_model(&other, server.uri());
    let http = Arc::new(HttpClient::default());
    let api = BedrockConverseStreamApi::new(Arc::clone(&http), Arc::new(MapEnv::default()));
    let anthropic = AnthropicMessagesApi::new(http);
    let mut options = transport_options(Some("echoed-session-key"), None);
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&hooks);
    options.on_payload = Some(Arc::new(move |body, _| {
        lock(&recorded).push(body.clone());
        Box::pin(async { Ok(None) })
    }));
    let mut expected_total = 0;
    for (provider, session, attempts) in [
        ("bedrock", Some("one"), 2),
        ("bedrock", Some("one"), 1),
        ("anthropic", Some("one"), 1),
        ("anthropic", Some("two"), 2),
        ("bedrock", Some("two"), 1),
        ("bedrock", None, 2),
        ("bedrock", None, 2),
    ] {
        let mut call = options.clone();
        call.session_id = session.map(str::to_owned);
        let mut stream = if provider == "bedrock" {
            api.stream(&model, test_transcript(&case), call)
        } else {
            anthropic.stream(&anthropic_model, test_transcript(&other), call)
        };
        while stream.next().await.is_some() {
            assert!(
                !format!("{:?}", stream.partial()).contains("echoed-session-key"),
                "{provider} partial"
            );
        }
        let message = stream.result().await;
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("capture"));
        expected_total += attempts;
        assert_eq!(requests.len(), expected_total, "{provider} actual requests");
        let sent = std::mem::take(&mut *lock(&hooks));
        assert_eq!(sent.len(), attempts, "{provider} hook count");
        assert_eq!(message.stop_reason, StopReason::Error);
        let kind = format!("{provider}_strict_tools_fallback");
        assert_eq!(
            message
                .diagnostics
                .iter()
                .flatten()
                .filter(|d| d.kind == kind)
                .count(),
            attempts - 1
        );
        for (index, hook) in sent.iter().enumerate() {
            let req = &requests[requests.len() - attempts + index];
            let body: Value =
                serde_json::from_slice(&req.body).unwrap_or_else(|e| panic!("body: {e}"));
            for payload in [hook, &body] {
                let strict = |i: usize| {
                    if provider == "bedrock" {
                        payload["toolConfig"]["tools"][i]["toolSpec"]["strict"] == true
                    } else {
                        payload["tools"][i]["strict"] == true
                    }
                };
                assert_eq!(
                    strict(0),
                    attempts == 2 && index == 0,
                    "{provider} preferred"
                );
                assert!(strict(1), "{provider} required");
            }
        }
    }
}

/// Capture both sides of the adapter boundary, including the first observable partial.
async fn published(anthropic: bool, body: Vec<u8>, marker: &str) -> (AssistantMessage, String) {
    use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
    use wiremock::{Mock, MockServer, ResponseTemplate};
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body))
        .mount(&server)
        .await;
    let fixture = vector("vectors/ai/bedrock-stream.json");
    let mut model = test_model(&fixture, server.uri());
    let api: Box<dyn ChatApi> = if anthropic {
        model.api = "anthropic-messages".into();
        model.provider = "anthropic".into();
        Box::new(AnthropicMessagesApi::new(Arc::new(HttpClient::default())))
    } else {
        Box::new(test_api(MapEnv::default()))
    };
    let mut options = transport_options(Some(marker), None);
    let callbacks = Arc::new(Mutex::new(Vec::new()));
    let hooks = Arc::clone(&callbacks);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        lock(&hooks).push(event.clone());
        Box::pin(async {})
    }));
    let mut stream = api.stream(&model, test_transcript(&fixture), options);
    let mut observed = Vec::new();
    while let Some(event) = stream.next().await {
        observed.push(format!(
            "{event:?} {:?} {}",
            stream.partial(),
            json!(stream.partial())
        ));
    }
    let result = stream.result().await;
    observed.push(format!(
        "{result:?} {} {:?}",
        json!(result),
        lock(&callbacks)
    ));
    (result, observed.join("\n"))
}

fn sse(events: &[Value]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut body = String::new();
    for event in events {
        let kind = event["type"].as_str().unwrap_or_default();
        write!(body, "event: {kind}\ndata: {event}\n\n").unwrap_or_else(|_| panic!("SSE fixture"));
    }
    body.into_bytes()
}

fn tool_body(anthropic: bool, id: &str, name: &str, pieces: &[&str]) -> Vec<u8> {
    if anthropic {
        let mut events = vec![
            json!({"type":"message_start","message":{}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":id,"name":name,"input":{}}}),
        ];
        events.extend(pieces.iter().map(|piece|json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":piece}})));
        events.extend([
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
            json!({"type":"message_stop"}),
        ]);
        return sse(&events);
    }
    let mut frames = vec![
        message_start_frame(),
        event_frame(
            "contentBlockStart",
            &json!({"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":id,"name":name}}})
                .to_string(),
        ),
    ];
    frames.extend(pieces.iter().map(|piece| {
        event_frame(
            "contentBlockDelta",
            &json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":piece}}}).to_string(),
        )
    }));
    frames.extend([
        event_frame("contentBlockStop", r#"{"contentBlockIndex":0}"#),
        event_frame("messageStop", r#"{"stopReason":"tool_use"}"#),
    ]);
    frames.concat()
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_tool_privacy() {
    let marker = "probe-314159";
    let mut violations = Vec::new();
    for anthropic in [false, true] {
        for (label, id, name, input, key) in [
            ("raw", "c", "read", r#"{"path":"probe-314159"}"#, marker),
            (
                "escaped",
                "c",
                "read",
                r#"{"path":"probe-\u003314159"}"#,
                marker,
            ),
            ("number", "c", "read", r#"{"path":314159}"#, "314159"),
            (
                "decoded number",
                "c",
                "read",
                r#"{"path":[3.14159e5]}"#,
                "314159",
            ),
            // The first value is visible in partials, not in the final object.
            (
                "overwritten",
                "c",
                "read",
                r#"{"n":3.14159e5,"n":0}"#,
                "314159",
            ),
            ("id", marker, "read", "{}", marker),
            ("name", "c", marker, "{}", marker),
        ] {
            for split in 0..input.len() {
                let parts = [&input[..split], &input[split..]];
                let (message, output) =
                    published(anthropic, tool_body(anthropic, id, name, &parts), key).await;
                if message.stop_reason != StopReason::Error
                    || !message.content.is_empty()
                    || output.contains("probe-")
                    || output.contains("ToolcallDelta")
                    || output.contains("partial_json")
                    || output.contains("toolUseId")
                {
                    violations.push((anthropic, label, split));
                    break;
                }
            }
        }
        let (message, output) = published(
            anthropic,
            tool_body(anthropic, "c", "read", &[r#"{"path":"pro"#, r#"bes"}"#]),
            marker,
        )
        .await;
        assert_eq!(message.stop_reason, StopReason::ToolUse, "clean tool");
        assert_eq!(json!(message)["content"][0]["arguments"]["path"], "probes");
        assert!(output.contains("ToolcallDelta"));
    }
    assert!(violations.is_empty(), "unsafe calls: {violations:?}");
}

fn orphan_and_tool_body(anthropic: bool, orphan: &str, input: &str) -> Vec<u8> {
    if anthropic {
        return sse(&[
            json!({"type":"message_start","message":{}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":orphan}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c","name":"read","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":input}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
            json!({"type":"message_stop"}),
        ]);
    }
    [
        message_start_frame(),
        event_frame(
            "contentBlockDelta",
            &json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":orphan}}}).to_string(),
        ),
        event_frame(
            "contentBlockStart",
            &json!({"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":"c","name":"read"}}})
                .to_string(),
        ),
        event_frame(
            "contentBlockDelta",
            &json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":input}}}).to_string(),
        ),
        event_frame("contentBlockStop", r#"{"contentBlockIndex":0}"#),
        event_frame("messageStop", r#"{"stopReason":"tool_use"}"#),
    ]
    .concat()
}

fn orphan_only_body(anthropic: bool, input: &str) -> Vec<u8> {
    if anthropic {
        return sse(&[
            json!({"type":"message_start","message":{}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":input}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ]);
    }
    [
        message_start_frame(),
        event_frame(
            "contentBlockDelta",
            &json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":input}}}).to_string(),
        ),
        event_frame("messageStop", r#"{"stopReason":"end_turn"}"#),
    ]
    .concat()
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_tool_orphan_delta_privacy() {
    let secret = "314159";
    for anthropic in [false, true] {
        let (message, output) = published(
            anthropic,
            orphan_and_tool_body(anthropic, "{}", r#"{"path":3.14159e5}"#),
            secret,
        )
        .await;
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "anthropic={anthropic}: orphan delta masked secret"
        );
        assert!(
            message.content.is_empty(),
            "anthropic={anthropic}: contaminated tool content leaked"
        );
        for forbidden in [
            secret,
            "ToolcallDelta",
            "ToolcallEnd",
            "partial_json",
            "toolUseId",
        ] {
            assert!(
                !output.contains(forbidden),
                "anthropic={anthropic}: leaked {forbidden}"
            );
        }

        let (clean, _) = published(
            anthropic,
            orphan_and_tool_body(anthropic, "{}", r#"{"path":"clean"}"#),
            secret,
        )
        .await;
        assert_eq!(
            clean.stop_reason,
            StopReason::ToolUse,
            "anthropic={anthropic}: clean call after orphan delta failed: {:?}",
            clean.error_message
        );
        assert_eq!(json!(clean)["content"][0]["arguments"]["path"], "clean");

        let (overwritten, overwritten_output) = published(
            anthropic,
            tool_body(
                anthropic,
                "c",
                "read",
                &[r#"{"path":"probe-\u0033"#, r#"14159","path":"clean"}"#],
            ),
            "probe-314159",
        )
        .await;
        assert_eq!(
            overwritten.stop_reason,
            StopReason::Error,
            "anthropic={anthropic}: overwritten split escape bypassed validation"
        );
        assert_eq!(overwritten.content, []);
        assert!(!overwritten_output.contains("probe-314159"));

        let (orphan_msg, orphan_out) = published(
            anthropic,
            orphan_only_body(anthropic, r#"{"path":3.14159e5}"#),
            secret,
        )
        .await;
        assert_eq!(orphan_msg.stop_reason, StopReason::Stop);
        assert!(!orphan_out.contains(secret));
        assert!(!orphan_out.contains("partial_json"));
    }

    let replaced_body = sse(&[
        json!({"type":"message_start","message":{}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"a","name":"read","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"b","name":"read","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":r#"{"path":3.14159e5}"#}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
        json!({"type":"message_stop"}),
    ]);
    let (replaced, replaced_out) = published(true, replaced_body, secret).await;
    assert_eq!(
        replaced.stop_reason,
        StopReason::Error,
        "replaced open tool bypassed validation"
    );
    assert!(
        replaced.content.iter().all(|block| matches!(
            block,
            AssistantContentBlock::ToolCall(call) if call.id == "a" && call.arguments.is_empty()
        )),
        "contaminated replaced tool leaked: {:?}",
        replaced.content
    );
    assert!(!replaced_out.contains(secret));
    assert!(!replaced_out.contains(r#""id":"b""#));
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_tool_chunking_boundaries() {
    let unrelated = "probe-314159";
    for anthropic in [false, true] {
        for count in [510_usize, 1021, 2046] {
            let expected = "a".repeat(count);
            let whole = format!(r#"{{"path":"{expected}"}}"#);
            let (baseline, _) = published(
                anthropic,
                tool_body(anthropic, "c", "read", &[&whole]),
                unrelated,
            )
            .await;
            assert_eq!(baseline.stop_reason, StopReason::ToolUse);

            let mut pieces = Vec::with_capacity(count + 2);
            pieces.push(r#"{"path":""#);
            pieces.extend(std::iter::repeat_n("a", count));
            pieces.push(r#""}"#);
            let (chunked, output) = published(
                anthropic,
                tool_body(anthropic, "c", "read", &pieces),
                unrelated,
            )
            .await;
            assert_eq!(
                chunked.stop_reason,
                StopReason::ToolUse,
                "anthropic={anthropic}, count={count}: {:?}",
                chunked.error_message
            );
            assert_eq!(
                json!(chunked)["content"][0]["arguments"]["path"],
                json!(baseline)["content"][0]["arguments"]["path"]
            );
            assert!(output.contains("ToolcallDelta"));
        }

        let mut tainted = Vec::with_capacity(1026);
        tainted.push(r#"{"path":""#);
        tainted.extend(std::iter::repeat_n("a", 1024));
        tainted.push(r#"probe-314159"}"#);
        let (rejected, output) = published(
            anthropic,
            tool_body(anthropic, "c", "read", &tainted),
            unrelated,
        )
        .await;
        assert_eq!(
            rejected.stop_reason,
            StopReason::Error,
            "anthropic={anthropic}: secret past 1024 fragments must be rejected"
        );
        assert_eq!(rejected.content, []);
        assert!(!output.contains(unrelated));
        assert!(!output.contains("ToolcallDelta"));
    }
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_mixed_fields() {
    let marker = "probe-314159";
    let mut leaks = Vec::new();
    for anthropic in [false, true] {
        for split in 1..marker.len() {
            let (left, right) = marker.split_at(split);
            let body = if anthropic {
                sse(&[
                    json!({"type":"message_start","message":{}}),
                    json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
                    json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":left}}),
                    json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"unrelated"}}),
                    json!({"type":"content_block_delta","index":0,"delta":{"type":"text","text":"not a text_delta"}}),
                    json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":right}}),
                    json!({"type":"content_block_stop","index":0}),
                    json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
                    json!({"type":"message_stop"}),
                ])
            } else {
                [
                    message_start_frame(),
                    event_frame(
                        "contentBlockDelta",
                        &json!({"contentBlockIndex":0,"delta":{"text":left}}).to_string(),
                    ),
                    reasoning_frame(0, "text", "unrelated"),
                    reasoning_frame(1, "text", "clean"),
                    event_frame(
                        "contentBlockDelta",
                        &json!({"contentBlockIndex":0,"delta":{"text":right}}).to_string(),
                    ),
                    event_frame("contentBlockStop", r#"{"contentBlockIndex":0}"#),
                    event_frame("contentBlockStop", r#"{"contentBlockIndex":1}"#),
                    event_frame("messageStop", r#"{"stopReason":"end_turn"}"#),
                ]
                .concat()
            };
            let (message, output) = published(anthropic, body, marker).await;
            if output.contains(marker) || json!(message)["content"][0]["text"] != "<redacted>" {
                leaks.push((anthropic, split));
            }
            if !anthropic {
                assert_eq!(json!(message)["content"][1]["thinking"], "clean");
            }
        }
    }
    assert!(leaks.is_empty(), "mixed fields: {leaks:?}");
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_anthropic_error_flush() {
    let mut body = sse(&[
        json!({"type":"message_start","message":{}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"All tests"}}),
    ]);
    body.extend_from_slice(b"event: error\ndata: denied\n\n");
    for key in ["zk-probe-314159", "sk-probe-314159"] {
        let (result, output) = published(true, body.clone(), key).await;
        assert_eq!(result.stop_reason, StopReason::Error);
        assert!(
            result
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains("denied"))
        );
        assert_eq!(json!(result)["content"][0]["text"], "All tests");
        assert!(output.contains("TextDelta") && output.contains("text_delta"));
    }
    let truncated = sse(&[
        json!({"type":"message_start","message":{}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"safe sk-probe-"}}),
    ]);
    let (result, output) = published(true, truncated, "sk-probe-314159").await;
    assert_eq!(result.stop_reason, StopReason::Error);
    assert!(!output.contains("sk-probe-"));
    assert_eq!(json!(result)["content"][0]["text"], "safe <redacted>");
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_preparation_privacy() {
    let vectors = vector("vectors/ai/bedrock-request.json");
    let mut case = vector_case(&vectors, "unsupported-image").clone();
    let server = wiremock::MockServer::start().await;
    let model = test_model(&case, server.uri());
    let marker = format!("image/probe-{}", server.address().port());
    case["context"]["messages"][0]["content"][0]["mimeType"] = json!(marker);
    for (bearer, secret, clean) in [
        (Some(marker.as_str()), "signing", false),
        (None, marker.as_str(), false),
        (Some("unrelated"), "signing", true),
    ] {
        let api = test_api(map_env(&[
            ("AWS_ACCESS_KEY_ID", "access"),
            ("AWS_SECRET_ACCESS_KEY", secret),
        ]));
        let mut options = BedrockOptions::default();
        options.bearer_token = bearer.map(Into::into);
        let mut stream = api.stream_with(&model, test_transcript(&case), options);
        while let Some(event) = stream.next().await {
            if !clean {
                assert!(
                    !format!("{event:?} {:?}", stream.partial()).contains(&marker),
                    "preparation event leaked"
                );
            }
        }
        let result = stream.result().await;
        assert_eq!(result.stop_reason, StopReason::Error);
        assert_eq!(
            result
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains(&marker)),
            clean
        );
    }
    assert!(
        server
            .received_requests()
            .await
            .is_some_and(|r| r.is_empty())
    );
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_truncated_signature() {
    signature_stream(true).await;
}

#[tokio::test]
async fn bedrock_signed_stream_never_retries_or_exposes_a_signature() {
    signature_stream(false).await;
}

async fn signature_stream(truncate: bool) {
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};
    let vectors = vector("vectors/ai/bedrock-request.json");
    let case = vector_case(&vectors, "tools-strict-auto");
    let server = MockServer::start().await;
    let signature = Arc::new(Mutex::new(String::new()));
    let recorded = Arc::clone(&signature);
    Mock::given(wiremock::matchers::method("POST"))
        .respond_with(move |request: &Request| {
            let (_, sig) = request
                .headers
                .get("authorization")
                .and_then(|header| header.to_str().ok())
                .and_then(|v| v.rsplit_once("Signature="))
                .unwrap_or_else(|| panic!("no signature"));
            sig.clone_into(&mut lock(&recorded));
            let stop = json!({"stopReason":format!("Too many strict tools (21) {sig}")});
            let frames = [
                message_start_frame(),
                event_frame(
                    "contentBlockDelta",
                    &json!({"contentBlockIndex":0,"delta":{"text":format!("safe {}",&sig[..31])}})
                        .to_string(),
                ),
                event_frame(
                    "contentBlockDelta",
                    &json!({"contentBlockIndex":0,"delta":{"text":&sig[31..]}}).to_string(),
                ),
                event_frame("contentBlockStop", r#"{"contentBlockIndex":0}"#),
                event_frame("messageStop", &stop.to_string()),
            ];
            let mut bytes = frames.concat();
            if truncate {
                bytes.truncate(frames[0].len() + frames[1].len() + 12);
            }
            ResponseTemplate::new(200)
                .insert_header("x-amzn-requestid", "probe-id")
                .set_body_bytes(bytes)
        })
        .mount(&server)
        .await;
    let api = test_api(map_env(&[
        ("AWS_ACCESS_KEY_ID", "access-marker"),
        ("AWS_SECRET_ACCESS_KEY", "secret-marker"),
    ]));
    let model = test_model(case, server.uri());
    let mut options = StreamOptions::default();
    let hooks = Arc::new(Mutex::new(Vec::new()));
    let captured_events = Arc::clone(&hooks);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        lock(&captured_events).push(event.clone());
        Box::pin(async {})
    }));
    let mut stream = api.stream(&model, test_transcript(case), options);
    while let Some(event) = stream.next().await {
        let text = format!("{event:?} {:?}", stream.partial());
        let sig = lock(&signature).clone();
        assert_eq!(sig.len(), 64, "no signature captured");
        assert!(!text.contains(&sig[..31]), "exposed signature prefix");
        assert!(!text.contains(&sig[31..]), "exposed signature suffix");
    }
    let result = stream.result().await;
    let sig = lock(&signature).clone();
    let captured = format!("{:?}", lock(&hooks));
    assert!(
        !captured.contains(&sig[..31]) && !captured.contains(&sig[31..]),
        "split signature in hook"
    );
    assert_eq!(result.stop_reason, StopReason::Error, "stream failure lost");
    assert!(
        matches!(&result.content[..], [AssistantContentBlock::Text(text)] if text.text == "safe <redacted>"),
        "preserve only the safe prefix"
    );
    if truncate {
        assert!(
            result
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains("truncated frame")),
            "lost frame diagnostic"
        );
        assert!(
            json!(result.diagnostics).to_string().contains("probe-id"),
            "lost request ID"
        );
    } else {
        assert_eq!(
            result.raw_stop_reason.as_deref(),
            Some("Too many strict tools (21) <redacted>"),
            "mask the stop reason"
        );
    }
    assert_eq!(
        server.received_requests().await.map(|r| r.len()),
        Some(1),
        "no replay after streaming"
    );
}

#[tokio::test]
async fn bedrock_strict_limit_requires_both_exception_and_message() {
    use wiremock::{Mock, MockServer, ResponseTemplate};
    let vectors = vector("vectors/ai/bedrock-request.json");
    let case = vector_case(&vectors, "tools-strict-auto");
    let api =
        BedrockConverseStreamApi::new(Arc::new(HttpClient::default()), Arc::new(MapEnv::default()));
    for (code, message) in [
        ("OtherException", "Too many strict tools (21)"),
        ("ValidationException", "unrelated failure"),
    ] {
        let server = MockServer::start().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                ResponseTemplate::new(400).set_body_json(json!({"__type":code,"message":message})),
            )
            .mount(&server)
            .await;
        let model = test_model(case, server.uri());
        let mut options = transport_options(Some("marker"), None);
        options.session_id = Some(code.into());
        for count in 1..=2 {
            let result = api
                .stream(&model, test_transcript(case), options.clone())
                .result()
                .await;
            let requests = server
                .received_requests()
                .await
                .unwrap_or_else(|| panic!("capture"));
            assert_eq!(requests.len(), count, "{code}");
            assert_eq!(result.stop_reason, StopReason::Error);
            assert!(
                result
                    .diagnostics
                    .iter()
                    .flatten()
                    .all(|d| d.kind != "bedrock_strict_tools_fallback")
            );
            let body: Value = serde_json::from_slice(&requests[count - 1].body)
                .unwrap_or_else(|e| panic!("body: {e}"));
            assert_eq!(body["toolConfig"]["tools"][0]["toolSpec"]["strict"], true);
        }
    }
}

#[tokio::test]
async fn bedrock_shared_strict_fallback_protects_anthropic_responses() {
    use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES;
    use wiremock::{Mock, MockServer, ResponseTemplate};
    let vectors = vector("vectors/ai/bedrock-request.json");
    let mut case = vector_case(&vectors, "tools-strict-auto").clone();
    case["model"]["api"] = json!("anthropic-messages");
    case["model"]["provider"] = json!("anthropic");
    case["model"]["compat"] = json!({"supportsStrictTools":true});
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let mut leaks = Vec::new();
    for scenario in ["stream", "stop", "cap", "clean"] {
        let server = MockServer::start().await;
        let marker = format!("private-{}+/%", server.address().port());
        let mut options = transport_options(Some("initial"), None);
        options.headers = Some(JsonMap::from_iter([("X-Api-Key".into(), json!(marker))]));
        let model = test_model(&case, server.uri());
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error":{"type":"invalid_request_error","message":format!("Too many strict tools (21) {marker}")}})))
            .up_to_n_times(1)
            .mount(&server).await;
        let response = match scenario {
            "cap" => ResponseTemplate::new(403)
                .set_body_string(format!("{}{marker}", "x".repeat(MAX_ERROR_BODY_BYTES - 8))),
            "stream" => ResponseTemplate::new(200)
                .set_body_string(format!("event: error\ndata: denied {marker}\n\n")),
            _ => {
                let reason = if scenario == "stop" {
                    &marker
                } else {
                    "end_turn"
                };
                let start = json!({"type":"message_start","message":{"id":marker,"model":marker,"input_transformations":[{"reason":marker}]}});
                let delta = json!({"type":"message_delta","delta":{"stop_reason":reason}});
                let mut body = format!("event: message_start\ndata: {start}\n\n");
                for (index, split) in (1..marker.len()).enumerate() {
                    for event in [
                        json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}}),
                        json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":format!("safe {}",&marker[..split])}}),
                        json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":&marker[split..]}}),
                        json!({"type":"content_block_stop","index":index}),
                    ] {
                        use std::fmt::Write as _;
                        write!(
                            body,
                            "event: {}\ndata: {event}\n\n",
                            event["type"].as_str().unwrap_or_default()
                        )
                        .unwrap_or_else(|_| panic!("SSE fixture"));
                    }
                }
                ResponseTemplate::new(200).set_body_string(format!("{body}event: message_delta\ndata: {delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"))
            }
        };
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        let hooks = Arc::new(Mutex::new(String::new()));
        let recorded = Arc::clone(&hooks);
        options.on_provider_stream_event = Some(Arc::new(move |event, _| {
            if let Some(text) = event.pointer("/delta/text").and_then(Value::as_str) {
                lock(&recorded).push_str(text);
            }
            Box::pin(async {})
        }));
        let mut stream = api.stream(&model, test_transcript(&case), options);
        let mut exposed = false;
        while let Some(event) = stream.next().await {
            exposed |= format!("{event:?} {:?}", stream.partial()).contains("private-");
        }
        let result = stream.result().await;
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("capture"));
        assert_eq!(requests.len(), 2, "{scenario}");
        assert!(requests.iter().all(|r| r.headers["x-api-key"] == marker));
        assert_eq!(
            result.stop_reason,
            if scenario == "clean" {
                StopReason::Stop
            } else {
                StopReason::Error
            }
        );
        assert_eq!(
            result
                .diagnostics
                .iter()
                .flatten()
                .filter(|d| d.kind == "anthropic_strict_tools_fallback")
                .count(),
            1
        );
        if matches!(scenario, "clean" | "stop") {
            assert_eq!(result.content.len(), marker.len() - 1);
            assert!(result.content.iter().all(|block| matches!(block, AssistantContentBlock::Text(text) if text.text == "safe <redacted>")));
        }
        if exposed
            || lock(&hooks).contains(&marker)
            || format!("{result:?} {}", json!(result)).contains("private-")
        {
            leaks.push(scenario);
        }
    }
    assert!(leaks.is_empty(), "exposed in {leaks:?}");
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_reset_before_headers() {
    // pi retries the accepted POST. Without an idempotency key ovo must not.
    let case = ovo_testkit::support::vector_cases("vectors/ai/bedrock-signing.json")
        .into_iter()
        .find(|case| case["reset"] == true)
        .unwrap_or_else(|| panic!("missing reset trace"));
    assert_eq!(case["requests"].as_array().map(Vec::len), Some(2));
    assert_eq!(case["responses"], json!([403]));
    uncertain_post(false).await;
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_header_timeout() {
    uncertain_post(true).await;
}

async fn uncertain_post(stall: bool) {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    let address = listener.local_addr().unwrap_or_else(|e| panic!("{e}"));
    let model = test_model(&vectors, format!("http://{address}/private"));
    let api = BedrockConverseStreamApi::new(
        Arc::new(HttpClient::default()),
        Arc::new(map_env(&[("AWS_BEDROCK_SKIP_AUTH", "1")])),
    );
    let mut options = transport_options(None, None);
    options.timeout_ms = Some(1000);
    let statuses = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&statuses);
    options.on_response = Some(Arc::new(move |meta, _| {
        lock(&observed).push(meta.status);
        Box::pin(async {})
    }));
    let stream = api.stream(&model, test_transcript(&vectors), options);
    let mut count = 0;
    let serve = async {
        let mut held = None;
        loop {
            let (mut socket, _) = listener.accept().await.unwrap_or_else(|e| panic!("{e}"));
            let request = read_request(&mut socket)
                .await
                .unwrap_or_else(|| panic!("request"));
            assert!(
                request.headers["authorization"].starts_with("AWS4-HMAC-SHA256 "),
                "unsigned POST"
            );
            assert!(!request.body.is_empty(), "complete accepted request");
            count += 1;
            if stall && count == 1 {
                held = Some(socket);
            } else if count > 1 {
                drop(held.take());
                socket
                    .write_all(
                        b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await
                    .unwrap_or_else(|e| panic!("{e}"));
            }
        }
    };
    let result = tokio::select! {
        ()=serve=> unreachable!(),
        result=timeout(Duration::from_secs(10),stream.result())=>result.unwrap_or_else(|e|panic!("{e}")),
    };
    assert_eq!(
        result.stop_reason,
        StopReason::Error,
        "unknown acceptance must fail"
    );
    assert_eq!(count, 1, "never replay an accepted inference");
    assert!(lock(&statuses).is_empty(), "no status before the headers");
    assert!(
        result
            .error_message
            .as_deref()
            .is_some_and(|s| s.contains("acceptance is unknown")),
        "distinguish ambiguous acceptance from a denial"
    );
    assert!(
        !ovo_ai::retry::is_retryable_assistant_error(&result),
        "outer retries must not replay the POST"
    );
}

async fn strict_command_retry(trace: &Value) {
    use aws_smithy_types::date_time::{DateTime, Format};
    use wiremock::{Mock, MockServer, ResponseTemplate};
    let vectors = vector("vectors/ai/bedrock-request.json");
    let case = vector_case(&vectors, "tools-strict-auto");
    let server = MockServer::start().await;
    let before = DateTime::from(std::time::SystemTime::now()).secs();
    let date = DateTime::from_secs(
        before
            + trace["skewSeconds"]
                .as_i64()
                .unwrap_or_else(|| panic!("skew")),
    )
    .fmt(Format::HttpDate)
    .unwrap_or_else(|e| panic!("date: {e}"));
    Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("date", date.as_str())
                .set_body_json(
                    json!({"__type":"ValidationException","message":"Too many strict tools (21)"}),
                ),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("age", "0")
                .insert_header("date", date.as_str())
                .set_body_json(json!({"__type":"AccessDeniedException","message":"probe"})),
        )
        .mount(&server)
        .await;
    let model = test_model(case, server.uri());
    let api = BedrockConverseStreamApi::new(
        Arc::new(HttpClient::default()),
        Arc::new(map_env(&[("AWS_BEDROCK_SKIP_AUTH", "1")])),
    );
    let mut options = transport_options(None, None);
    options.session_id = Some("shared".into());
    let hooks = Arc::new(Mutex::new(0));
    let hook_count = Arc::clone(&hooks);
    options.on_payload = Some(Arc::new(move |_, _| {
        *lock(&hook_count) += 1;
        Box::pin(async { Ok(None) })
    }));
    let responses = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&responses);
    options.on_response = Some(Arc::new(move |meta, _| {
        lock(&observed).push(meta.status);
        Box::pin(async {})
    }));
    let result = api
        .stream(&model, test_transcript(case), options.clone())
        .result()
        .await;
    assert_eq!(
        result.stop_reason,
        StopReason::Error,
        "expected terminal denial"
    );
    let first_hooks = *lock(&hooks);
    let first_responses = lock(&responses).clone();
    let diagnostics = result.diagnostics.iter().flatten();
    assert!(
        diagnostics.clone().any(|d| {
            d.details
                .as_ref()
                .is_some_and(|details| details.get("status") == Some(&json!(403)))
        }),
        "expected final HTTP 403 diagnostic"
    );
    let fallbacks = diagnostics
        .filter(|d| d.kind == "bedrock_strict_tools_fallback")
        .count();
    api.stream(&model, test_transcript(case), options)
        .result()
        .await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("capture"));
    let strict: Vec<_> = requests
        .iter()
        .map(|r| {
            let body: Value =
                serde_json::from_slice(&r.body).unwrap_or_else(|e| panic!("body: {e}"));
            body["toolConfig"]["tools"][0]["toolSpec"]["strict"] == true
        })
        .collect();
    assert_eq!(
        json!(strict),
        trace["strictBodies"],
        "strict tools across attempts and next call"
    );
    assert_eq!(
        json!(requests[0].body == requests[1].body),
        trace["identical"],
        "command body reuse"
    );
    assert_eq!(
        json!(first_responses),
        trace["responses"],
        "response callback order"
    );
    assert_eq!(json!(first_hooks), trace["hooks"], "payload hooks");
    assert_eq!(json!(fallbacks), trace["fallbacks"], "fallback diagnostics");
    for (i, req) in requests.iter().take(2).enumerate() {
        let offset = trace["requests"][i]["signingOffset"]
            .as_i64()
            .unwrap_or_else(|| panic!("offset"));
        super::bedrock_signing::assert_offset(req, before, offset)
            .unwrap_or_else(|e| panic!("date: {e}"));
    }
}
