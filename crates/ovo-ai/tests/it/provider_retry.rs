//! Local HTTP attempts and response callbacks for the pi retry replays.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::options::StreamOptions;
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::AssistantStream;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::Model;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn script_text(value: &Value) -> &str {
    value
        .as_str()
        .unwrap_or_else(|| panic!("expected a string in the response script"))
}

pub(super) async fn serve(case: &Value, route: &str, query: (&str, &str)) -> MockServer {
    let server = MockServer::start().await;
    if case["abort"] == "before" {
        return server;
    }
    let scripts = case["responses"]
        .as_array()
        .map_or_else(|| std::slice::from_ref(case), Vec::as_slice);
    for (index, script) in scripts.iter().enumerate() {
        let mut template = if let Some(status) = script.get("status") {
            ResponseTemplate::new(
                serde_json::from_value::<u16>(status.clone())
                    .unwrap_or_else(|e| panic!("status: {e}")),
            )
            .set_body_bytes(script_text(&script["body"]))
            .append_header(
                "content-type",
                script["contentType"].as_str().unwrap_or("application/json"),
            )
        } else {
            ResponseTemplate::new(200)
                .set_body_raw(script_text(&script["sse"]), "text/event-stream")
        };
        if let Some(headers) = script["headers"].as_object() {
            for (name, value) in headers {
                let values = value
                    .as_array()
                    .map_or_else(|| std::slice::from_ref(value), Vec::as_slice);
                for item in values {
                    template = template.append_header(name.as_str(), script_text(item));
                }
            }
        }
        let mock = Mock::given(method("POST"))
            .and(path(route))
            .and(query_param(query.0, query.1))
            .respond_with(template);
        if index + 1 < scripts.len() {
            mock.up_to_n_times(1).mount(&server).await;
        } else {
            mock.mount(&server).await;
        }
    }
    server
}

pub(super) fn observe(case: &Value, options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let signal = CancellationToken::new();
    if case["abort"] == "before" {
        signal.cancel();
    }
    options.signal = Some(signal.clone());
    options.max_retries = serde_json::from_value(case["maxRetries"].clone())
        .unwrap_or_else(|e| panic!("maxRetries: {e}"));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&calls);
    let cancel = case["abort"] == "on-response";
    let cancel_success = case["abort"] == "on-success";
    options.on_response = Some(Arc::new(move |response, _| {
        let mut headers = response.headers.clone();
        // Wiremock supplies transport headers absent from the mock fetch.
        if headers.contains_key("content-type") {
            headers.shift_remove("date");
            headers.shift_remove("content-length");
        }
        captured
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(json!({"status": response.status, "headers": headers}));
        if cancel {
            signal.cancel();
            return Box::pin(std::future::pending());
        }
        if cancel_success && response.status == 200 {
            signal.cancel();
        }
        Box::pin(async {})
    }));
    calls
}

fn fixture(vectors: &Value) -> (Model, Context) {
    let model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    (model, context)
}

/// A pending success observer must be dropped before the stream terminates.
pub(super) async fn pending_success(api: &dyn ChatApi, vectors: &Value) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({"error":"busy"})))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    let (mut model, context) = fixture(vectors);
    model.base_url = server.uri();
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic-base".into());
    options.max_retries = Some(1);
    let signal = CancellationToken::new();
    options.signal = Some(signal.clone());
    let calls = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&calls);
    let dropped = CancellationToken::new();
    let guard = dropped.clone();
    options.on_response = Some(Arc::new(move |response, _| {
        captured
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(response.status);
        let signal = signal.clone();
        let success = response.status == 200;
        let guard = guard.clone();
        Box::pin(async move {
            if success {
                let _guard = guard.drop_guard();
                signal.cancel();
                std::future::pending::<()>().await;
            }
        })
    }));
    let mut stream = api.stream(&model, normalize_context(&context), options);
    let events = tokio::time::timeout(Duration::from_secs(5), stream.by_ref().collect::<Vec<_>>())
        .await
        .unwrap_or_else(|_| panic!("pending success observer stalled"));
    assert_eq!(
        *calls.lock().unwrap_or_else(PoisonError::into_inner),
        [429, 200],
        "response order"
    );
    assert!(dropped.is_cancelled(), "observer outlived the stream");
    assert!(
        matches!(
            events.as_slice(),
            [ovo_ai::stream::AssistantMessageEvent::Error {
                reason: ovo_ai::stream::ErrorReason::Aborted,
                ..
            }]
        ),
        "expected a single abort before start"
    );
    assert_eq!(
        stream.result().await.error_message.as_deref(),
        Some("Request aborted"),
        "abort before start"
    );
}

pub(super) fn capture_callbacks(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let values = Arc::new(Mutex::new(Vec::new()));
    let responses = Arc::clone(&values);
    options.on_response = Some(Arc::new(move |response, _| {
        responses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(json!({"status": response.status, "headers": response.headers}));
        Box::pin(async {})
    }));
    let events = Arc::clone(&values);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event.clone());
        Box::pin(async {})
    }));
    values
}

/// Serve exact HTTP/1 field bytes, including original casing, without a mock
/// library normalizing them before they reach the transport.
pub(super) async fn header_callbacks(
    api: &dyn ChatApi,
    vectors: &Value,
    header: &str,
    key: &str,
    reply: &[u8],
    markers: &[&str],
) -> (Vec<Value>, AssistantMessage) {
    use tokio::io::{AsyncBufReadExt as _, BufReader};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("listen: {e}"));
    let (mut model, context) = fixture(vectors);
    model.base_url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("address: {e}"))
    );
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic-base".into());
    options.headers = Some(serde_json::Map::from_iter([(
        header.into(),
        Value::from(key),
    )]));
    options.max_retries = Some(1);
    let callbacks = capture_callbacks(&mut options);
    let stream = api.stream(&model, normalize_context(&context), options);
    let result = tokio::time::timeout(Duration::from_secs(5), async {
        let (socket, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept: {e}"));
        let mut reader = BufReader::new(socket);
        let expected = format!("{header}: {key}\r\n");
        let mut found = false;
        loop {
            let mut line = Vec::new();
            reader
                .read_until(b'\n', &mut line)
                .await
                .unwrap_or_else(|e| panic!("read: {e}"));
            assert!(!line.is_empty(), "incomplete request");
            if line == b"\r\n" {
                break;
            }
            found |= line == expected.as_bytes();
        }
        assert!(found, "missing effective request credential");
        reader
            .get_mut()
            .write_all(reply)
            .await
            .unwrap_or_else(|e| panic!("write: {e}"));
        reader
            .get_mut()
            .shutdown()
            .await
            .unwrap_or_else(|e| panic!("close response: {e}"));
        private_result(stream, markers, &callbacks).await
    })
    .await
    .unwrap_or_else(|_| panic!("header callback stalled"));
    let calls = callbacks
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    (calls, result)
}

/// parity: AI-API-ANTHROPIC
/// parity: AI-API-GOOGLE
pub(super) async fn numeric_echoes(exact: &str, rounded: &str, key: &str) {
    use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
    use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
    use ovo_ai::http::client::HttpClient;
    use ovo_testkit::support::vector;

    let http = Arc::new(HttpClient::default());
    let anthropic: &dyn ChatApi = &AnthropicMessagesApi::new(Arc::clone(&http));
    let google: &dyn ChatApi = &GoogleGenerativeAiApi::new(http);
    // Keep the original decimal on the wire even beyond the parser's integer range.
    let body = format!(r#"{{"error":{{"code":429,"message":{exact},"detail":42}}}}"#);
    let limited = ResponseTemplate::new(429)
        .insert_header("retry-after", "61")
        .set_body_raw(body.clone(), "application/json");
    let sse = ResponseTemplate::new(200)
        .set_body_raw(format!("data: {body}\r\n\r\n"), "text/event-stream");
    let display = r#"{"error":{"code":429,"message":"<redacted>","detail":42}}"#;
    let google_vectors = vector("vectors/ai/google-stream.json");
    for (api, vectors, header, response, attempts, prefix) in [
        (
            anthropic,
            &vector("vectors/ai/anthropic-stream.json"),
            "x-api-key",
            limited.clone(),
            1,
            "Server requested 61s retry delay (max: 60s). 429 ",
        ),
        (google, &google_vectors, "x-goog-api-key", limited, 2, ""),
        (
            google,
            &google_vectors,
            "x-goog-api-key",
            sse,
            1,
            "got status: undefined. ",
        ),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        let (mut model, context) = fixture(vectors);
        model.base_url = server.uri();
        let mut options = StreamOptions::default();
        options.api_key = Some("synthetic-base".into());
        options.headers = Some(serde_json::Map::from_iter([(
            header.into(),
            Value::from(key),
        )]));
        options.max_retries = Some(1);
        let calls = capture_callbacks(&mut options);
        let stream = api.stream(&model, normalize_context(&context), options);
        let message = private_result(stream, &[exact, rounded], &calls).await;
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("request recording disabled"));
        assert_eq!(requests.len(), attempts, "{} retry count", model.api);
        assert!(
            requests.iter().all(|r| r.headers[header] == key),
            "unexpected effective {header}"
        );
        assert_eq!(
            calls.lock().unwrap_or_else(PoisonError::into_inner).len(),
            attempts,
            "{} response count",
            model.api
        );
        assert!(
            message.error_message == Some(format!("{prefix}{display}")),
            "wrong {} diagnostic",
            model.api
        );
    }
}

#[tokio::test]
async fn numeric_echoes_crossing_u64_stay_private() {
    // Node prints the same shortest decimal on both sides of this boundary.
    let boundary = 1_u128 << 64;
    let rounded = (boundary + 384).to_string();
    for value in [boundary + 1, boundary, boundary - 1] {
        let exact = value.to_string();
        numeric_echoes(&exact, &rounded, &exact).await;
    }
    for exponent in [21, 40, 100, 308] {
        let exact = format!("1{}1", "0".repeat(exponent - 1));
        numeric_echoes(&exact, &format!("1e+{exponent}"), &exact).await;
    }
}

/// Each possible cut before the last byte of the encoded credential suffix.
pub(super) fn suffix_cuts() -> impl Iterator<Item = (&'static str, usize)> {
    ["+suffix", "%2Bsuffix", r"\u002Bsuffix"]
        .into_iter()
        .flat_map(|suffix| (0..suffix.len()).map(move |cut| (suffix, cut)))
}

/// Slide the HTTP body limit across every byte of each encoded credential suffix.
pub(super) fn cut_echoes(marker: &str) -> impl Iterator<Item = String> {
    suffix_cuts().map(move |(suffix, cut)| {
        let padding = "x".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - marker.len() - cut);
        format!("{padding}{marker}{suffix}")
    })
}

pub(super) async fn private_result(
    mut stream: AssistantStream,
    markers: &[&str],
    callbacks: &Mutex<Vec<Value>>,
) -> AssistantMessage {
    let check = |text: &str| {
        assert!(
            markers.iter().all(|marker| !text.contains(marker)),
            "credential in provider output"
        );
    };
    let check_message = |message: &AssistantMessage| {
        check(&format!("{message:?}"));
        check(
            &ovo_ai::json::to_string(&Message::Assistant(Box::new(message.clone())))
                .unwrap_or_else(|e| panic!("serialization: {e}")),
        );
    };
    while let Some(event) = stream.next().await {
        check(&format!("{event:?}"));
        check(&ovo_ai::json::to_string(&event).unwrap_or_else(|e| panic!("serialization: {e}")));
        check_message(stream.partial());
    }
    let result = stream.result().await;
    check_message(&result);
    let calls = callbacks.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(!calls.is_empty(), "no response callback");
    check(&format!("{calls:?}"));
    check(&ovo_ai::json::to_string(&*calls).unwrap_or_else(|e| panic!("serialization: {e}")));
    result
}

#[derive(Clone, Copy, Debug)]
pub(super) enum End {
    Eof,
    Held,
    Excess,
}

/// The caller holds the socket until the client completes. Excess is a new
/// HTTP chunk, not just another byte in the chunk that reached the cap.
pub(super) async fn chunked(
    listener: tokio::net::TcpListener,
    body: &str,
    end: End,
    status: u16,
) -> std::io::Result<tokio::net::TcpStream> {
    let (mut socket, _) = listener.accept().await?;
    socket.read_exact(&mut [0; 4]).await?;
    let rest = match end {
        End::Eof => "0\r\n\r\n",
        End::Excess => "1\r\nx\r\n",
        End::Held => "",
    };
    let response = format!(
        "HTTP/1.1 {status} Response\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n{rest}",
        body.len()
    );
    socket.write_all(response.as_bytes()).await?;
    Ok(socket)
}

pub(super) async fn body_schedules(api: &dyn ChatApi, vectors: &Value) {
    let (mut model, context) = fixture(vectors);
    for end in [End::Held, End::Eof, End::Excess] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap_or_else(|e| panic!("listen: {e}"));
        let address = listener
            .local_addr()
            .unwrap_or_else(|e| panic!("address: {e}"));
        model.base_url = format!("http://{address}");
        let marker = format!("synthetic-boundary-{}", address.port());
        let mut options = StreamOptions::default();
        options.api_key = Some(format!("{marker}+suffix").into());
        let callbacks = capture_callbacks(&mut options);
        let tail = if matches!(end, End::Eof) {
            "clean"
        } else {
            &marker
        };
        let body = format!(
            "{}{tail}",
            "s".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - tail.len())
        );
        let stream = api.stream(&model, normalize_context(&context), options);
        let markers = [marker.as_str()];
        let (socket, result) = tokio::time::timeout(Duration::from_secs(4), async {
            tokio::join!(
                chunked(listener, &body, end, 400),
                private_result(stream, &markers, &callbacks)
            )
        })
        .await
        .unwrap_or_else(|_| panic!("stalled EOF probe"));
        drop(socket.unwrap_or_else(|e| panic!("chunked response: {e}")));
        let message = result
            .error_message
            .unwrap_or_else(|| panic!("missing HTTP error"));
        let expected = match end {
            End::Held => "<truncated>",
            End::Eof => &body,
            End::Excess => "response body exceeded 65536 bytes",
        };
        assert!(message.contains(expected), "wrong completion for {end:?}");
        assert!(
            matches!(end, End::Eof) || !message.contains("ssss"),
            "unconfirmed bytes for {end:?}"
        );
    }
}

pub(super) async fn interrupted_error(
    api: &dyn ChatApi,
    vectors: &Value,
    attempts: usize,
) -> AssistantMessage {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("listen: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("address: {e}"));
    let marker = format!("synthetic-interrupted-{}", addr.port());
    let serve = async {
        for _ in 0..attempts {
            let (mut socket, _) = listener
                .accept()
                .await
                .unwrap_or_else(|e| panic!("accept: {e}"));
            let mut buf = vec![0; 8192];
            let count = socket
                .read(&mut buf)
                .await
                .unwrap_or_else(|e| panic!("request: {e}"));
            assert!(count > 0, "missing provider request");
            let reply = format!(
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 61\r\nContent-Type: text/plain\r\nContent-Length: 4096\r\nConnection: close\r\n\r\nbusy {marker}"
            );
            socket
                .write_all(reply.as_bytes())
                .await
                .unwrap_or_else(|e| panic!("response: {e}"));
            socket
                .shutdown()
                .await
                .unwrap_or_else(|e| panic!("shutdown: {e}"));
        }
    };
    let (mut model, context) = fixture(vectors);
    model.base_url = format!("http://{addr}");
    let mut options = StreamOptions::default();
    options.api_key = Some(format!("{marker}+suffix").into());
    options.max_retries = Some(1);
    let callbacks = capture_callbacks(&mut options);
    let stream = api.stream(&model, normalize_context(&context), options);
    tokio::time::timeout(Duration::from_secs(5), async {
        let markers = [marker.as_str()];
        let ((), result) = tokio::join!(serve, private_result(stream, &markers, &callbacks));
        assert_eq!(
            callbacks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            attempts,
            "failed response count"
        );
        result
    })
    .await
    .unwrap_or_else(|_| panic!("interrupted HTTP response stalled"))
}
