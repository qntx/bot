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
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::AssistantMessage;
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
    let hold_after_write = case["holdAfterWrite"].as_bool() == Some(true);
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
        let content_type = content_type.as_str();
        let location_header = location
            .as_deref()
            .map_or_else(String::new, |target| format!("location: {target}\r\n"));
        let head = format!(
            "HTTP/1.1 {status} Status\r\ncontent-type: {content_type}\r\nx-amzn-requestid: rid-{name}\r\n{location_header}transfer-encoding: chunked\r\nconnection: close\r\n\r\n"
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

fn recorded(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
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
    while stream.next().await.is_some() {}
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
        Some("No Bedrock bearer token for provider: amazon-bedrock"),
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
    let (message, _) = tokio::time::timeout(std::time::Duration::from_secs(5), run)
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

#[tokio::test]
async fn bedrock_cancel_midstream_ends_owned_response() {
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
    let Some(first_frame) = body.get(..first_frame_len) else {
        panic!("simple vector first frame is incomplete")
    };
    let case = json!({
        "name": "cancel-midstream",
        "status": 200,
        "chunks": [base64::engine::general_purpose::STANDARD.encode(first_frame)],
        "holdAfterWrite": true,
    });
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
    let mut saw_start = false;
    while let Some(event) = stream.next().await {
        if matches!(event, AssistantMessageEvent::Start) {
            saw_start = true;
            signal.cancel();
        }
    }
    let message = stream.result().await;
    assert!(saw_start, "the held response must emit its first frame");
    assert_eq!(
        message.stop_reason,
        StopReason::Aborted,
        "mid-stream cancellation must terminate as aborted"
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Request aborted"),
        "abort error"
    );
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
