//! Replays the Bedrock binary `EventStream` vectors through the bearer transport.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine as _;
use futures::StreamExt;
use ovo_ai::api::bedrock_converse_stream::{BedrockConverseStreamApi, BedrockOptions};
use ovo_ai::auth::MapEnv;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Map as JsonMap, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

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
    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let mut received = Vec::new();
        let mut buffer = [0_u8; 4096];
        let request = loop {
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
                    break CapturedRequest {
                        path,
                        method,
                        headers,
                        body,
                    };
                }
            }
            let Ok(read) = socket.read(&mut buffer).await else {
                return;
            };
            if read == 0 {
                return;
            }
            received.extend_from_slice(&buffer[..read]);
        };
        *lock(&task_captured) = Some(request);
        let content_type = if status == 200 {
            "application/vnd.amazon.eventstream"
        } else {
            "application/json"
        };
        let head = format!(
            "HTTP/1.1 {status} Status\r\ncontent-type: {content_type}\r\nx-amzn-requestid: rid-{name}\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n"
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

fn recorded(
    event: &AssistantMessageEvent,
    partial: &ovo_ai::types::message::AssistantMessage,
) -> Value {
    let value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|error| panic!("event: {error}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            json!({ "type": value["type"], "reason": value["reason"] })
        }
        AssistantMessageEvent::ToolcallStart { content_index }
        | AssistantMessageEvent::ToolcallDelta { content_index, .. }
        | AssistantMessageEvent::ToolcallEnd { content_index, .. } => {
            let mut partial: Value =
                ovo_ai::json::to_string(&Message::Assistant(Box::new(partial.clone())))
                    .and_then(|text| ovo_ai::json::from_str(&text))
                    .unwrap_or_else(|error| panic!("partial: {error}"));
            partial
                .as_object_mut()
                .unwrap_or_else(|| panic!("partial object"))
                .shift_remove("timestamp");
            let block = partial
                .get("content")
                .and_then(Value::as_array)
                .and_then(|content| content.get(*content_index))
                .cloned()
                .unwrap_or(Value::Null);
            let mut fields = value.as_object().cloned().unwrap_or_default();
            fields.shift_remove("partial");
            fields.insert("block".into(), block);
            Value::Object(fields)
        }
        _ => value,
    }
}

fn engine_error_case(name: &str) -> bool {
    matches!(
        name,
        "malformed-json" | "denied-text" | "truncated-frame" | "bad-crc"
    )
}

fn message_value(message: ovo_ai::types::message::AssistantMessage) -> Value {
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
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|error| panic!("context: {error}"));
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::default());
    let api = BedrockConverseStreamApi::new(http, env);
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let mut options = base_options(case);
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
        events.push(recorded(&event, stream.partial()));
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
