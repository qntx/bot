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
            .set_body_raw(
                script_text(&script["body"]),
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
        if cancel || (cancel_success && response.status == 200) {
            signal.cancel();
        }
        Box::pin(async {})
    }));
    calls
}

/// Exercise cancellation while the callback future itself owns the response wait.
pub(super) async fn pending_response(api: &dyn ChatApi, model: &Model, context: &Context) {
    use ovo_ai::stream::{AssistantMessageEvent, ErrorReason};
    for cancel_status in [429, 200] {
        let server = MockServer::start().await;
        for status in [429, 200] {
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(status))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }
        let mut model = model.clone();
        model.base_url = server.uri();
        let mut options = StreamOptions::default();
        options.api_key = Some("synthetic-cancellation".into());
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
            let cancel = response.status == cancel_status;
            let signal = signal.clone();
            let guard = guard.clone();
            Box::pin(async move {
                if cancel {
                    let _drop = guard.drop_guard();
                    signal.cancel();
                    std::future::pending::<()>().await;
                }
            })
        }));
        let mut stream = api.stream(&model, normalize_context(context), options);
        let events =
            tokio::time::timeout(Duration::from_secs(5), stream.by_ref().collect::<Vec<_>>())
                .await
                .unwrap_or_else(|_| panic!("cancelled response callback stalled"));
        assert!(
            dropped.is_cancelled(),
            "callback future survived cancellation"
        );
        assert!(
            matches!(events.as_slice(), [AssistantMessageEvent::Error { reason: ErrorReason::Aborted, error_message }] if error_message == "Request aborted"),
            "expected a single aborted error while awaiting {cancel_status}"
        );
        let expected: &[u16] = if cancel_status == 429 {
            &[429]
        } else {
            &[429, 200]
        };
        assert_eq!(
            calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_slice(),
            expected,
            "response order"
        );
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("request recording disabled"));
        assert_eq!(requests.len(), expected.len(), "request count");
    }
}

pub(super) fn capture_callbacks(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let values = capture_events(options);
    let responses = Arc::clone(&values);
    options.on_response = Some(Arc::new(move |response, _| {
        responses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(json!({"status": response.status, "headers": response.headers}));
        Box::pin(async {})
    }));
    values
}

pub(super) fn capture_events(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let values = Arc::new(Mutex::new(Vec::new()));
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

/// HTTP normalizes names, but never values. Check both callback projections.
pub(super) async fn normalized_header_names(
    api: &dyn ChatApi,
    vectors: &Value,
    credential: &str,
    response: ResponseTemplate,
) -> AssistantMessage {
    let marker = format!("synthetic-header-{}", std::process::id());
    let key = format!("{marker}-UpperCase");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            response
                .insert_header(format!("X-{key}"), "data")
                .insert_header("X-Neighbor", "casecontrol"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic-base".into());
    options.headers = Some(serde_json::Map::from_iter([
        (credential.into(), Value::from(key.clone())),
        ("Authorization".into(), Value::from("Bearer CaseControl")),
    ]));
    options.max_retries = Some(1);
    let calls = capture_callbacks(&mut options);
    let stream = api.stream(&model, normalize_context(&context), options);
    let result = private_result(stream, &[&marker], &calls).await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("request recording disabled"));
    assert!(
        requests[0].headers[credential] == key,
        "missing effective key"
    );
    let calls = calls.lock().unwrap_or_else(PoisonError::into_inner);
    if calls[0]["status"] == 200 {
        assert!(calls.len() > 1, "expected provider event headers");
    }
    for headers in std::iter::once(&calls[0]["headers"]).chain(
        calls[1..]
            .iter()
            .map(|event| &event["sdkHttpResponse"]["headers"]),
    ) {
        assert_eq!(headers["x-<redacted>"], "data", "mask only the echoed name");
        assert_eq!(
            headers["x-neighbor"], "casecontrol",
            "preserve clean values"
        );
    }
    drop(calls);
    result
}

/// Raw HTTP preserves non-ASCII field bytes and custom reason phrases.
pub(super) async fn echoed_header(
    api: &dyn ChatApi,
    vectors: &Value,
    credential: &str,
    suffix: &str,
    retries: u32,
    reply: impl Fn(&str, &str) -> Vec<u8> + Sync,
) -> (AssistantMessage, Vec<Value>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("listen: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("address: {e}"));
    let marker = format!("synthetic-byte-{}", addr.port());
    let key = format!("{marker}{suffix}");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = format!("http://{addr}");
    let mut options = StreamOptions::default();
    options.api_key = Some("synthetic-base".into());
    options.headers = Some(serde_json::Map::from_iter([(
        credential.into(),
        Value::from(key.clone()),
    )]));
    options.max_retries = Some(retries);
    let calls = capture_callbacks(&mut options);
    let stream = api.stream(&model, normalize_context(&context), options);
    let server = async {
        let response = reply(&key, &marker);
        let prefix = format!("{credential}: ");
        let mut sockets = Vec::new();
        for _ in 0..=retries {
            let (mut socket, _) = listener
                .accept()
                .await
                .unwrap_or_else(|e| panic!("accept: {e}"));
            let mut request = Vec::new();
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                assert!(
                    socket
                        .read_buf(&mut request)
                        .await
                        .unwrap_or_else(|e| panic!("read: {e}"))
                        > 0,
                    "incomplete request headers"
                );
            }
            let incoming = request.split(|&b| b == b'\n').find_map(|line| {
                let (name, value) = line.split_at_checked(prefix.len())?;
                name.eq_ignore_ascii_case(prefix.as_bytes())
                    .then(|| value.trim_ascii())
            });
            assert!(
                incoming == Some(key.as_bytes()),
                "unexpected effective key bytes"
            );
            socket
                .write_all(&response)
                .await
                .unwrap_or_else(|e| panic!("write: {e}"));
            // Don't reset the connection by dropping a socket with unread POST bytes.
            sockets.push(socket);
        }
        sockets
    };
    let markers = [marker.as_str()];
    let (_sockets, result) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(server, private_result(stream, &markers, &calls))
    })
    .await
    .unwrap_or_else(|_| panic!("provider stalled"));
    let calls = calls.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if calls[0]["status"] != 200 {
        assert_eq!(calls.len(), retries as usize + 1, "failed response count");
    }
    (result, calls)
}

/// Fetch preserves each header byte, including bytes that are not valid UTF-8.
pub(super) async fn success_header_echo(api: &dyn ChatApi, vectors: &Value, credential: &str) {
    let sse = script_text(&vectors["cases"][0]["sse"]);
    let (result, calls) = echoed_header(api, vectors, credential, "é", 0, |key, marker| {
        let mut reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nX-Echo: {key}\r\nX-Echo: {marker}",
            sse.len()
        ).into_bytes();
        reply.extend_from_slice(b"\xe9\r\nX-Detail: caf\xe9\r\n\r\n");
        reply.extend_from_slice(sse.as_bytes());
        reply
    }).await;
    assert_eq!(
        result.stop_reason,
        ovo_ai::types::content::StopReason::Stop,
        "clean stream must finish"
    );
    assert_eq!(calls[0]["status"], 200, "response precedes stream events");
    let events = vectors["cases"][0]["providerEvents"]
        .as_array()
        .unwrap_or_else(|| panic!("missing reference events"));
    assert_eq!(
        calls.len(),
        1 + events.len(),
        "one callback per response and event"
    );
    let check = |headers: &Value| {
        assert_eq!(
            headers["x-echo"], "<redacted>, <redacted>",
            "mask both byte spellings"
        );
        assert_eq!(headers["x-detail"], "café", "preserve clean bytes");
    };
    check(&calls[0]["headers"]);
    for (event, expected) in calls[1..].iter().zip(events) {
        if expected.get("sdkHttpResponse").is_some() {
            check(&event["sdkHttpResponse"]["headers"]);
        }
    }
}

/// Slide the HTTP body limit across every byte of each encoded credential suffix.
pub(super) fn cut_echoes(marker: &str) -> impl Iterator<Item = String> {
    ["+suffix", "%2Bsuffix", r"\u002Bsuffix"]
        .into_iter()
        .flat_map(move |suffix| {
            (0..suffix.len()).map(move |cut| {
                let padding =
                    "x".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - marker.len() - cut);
                format!("{padding}{marker}{suffix}")
            })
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

#[derive(Clone, Copy)]
pub(super) enum Ending {
    Held,
    Complete,
    Excess,
}

/// Returning the socket lets the test keep the connection open independently of EOF.
pub(super) async fn chunked_response(
    listener: &tokio::net::TcpListener,
    status: u16,
    body: &str,
    ending: Ending,
) -> tokio::net::TcpStream {
    let (mut socket, _) = listener
        .accept()
        .await
        .unwrap_or_else(|e| panic!("accept: {e}"));
    socket
        .read_exact(&mut [0; 4])
        .await
        .unwrap_or_else(|e| panic!("request: {e}"));
    let tail = match ending {
        Ending::Held => "",
        Ending::Complete => "0\r\n\r\n",
        Ending::Excess => "1\r\nx\r\n",
    };
    let response = format!(
        "HTTP/1.1 {status} Test\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n{tail}",
        body.len()
    );
    socket
        .write_all(response.as_bytes())
        .await
        .unwrap_or_else(|e| panic!("response: {e}"));
    socket
}

pub(super) async fn boundary_errors(api: &dyn ChatApi, vectors: &Value) {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    for ending in [Ending::Held, Ending::Complete, Ending::Excess] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap_or_else(|e| panic!("listen: {e}"));
        let addr = listener
            .local_addr()
            .unwrap_or_else(|e| panic!("address: {e}"));
        model.base_url = format!("http://{addr}");
        let marker = format!("synthetic-boundary-{}", addr.port());
        let mut options = StreamOptions::default();
        options.api_key = Some(format!("{marker}+suffix").into());
        let callbacks = capture_callbacks(&mut options);
        let stream = api.stream(&model, normalize_context(&context), options);
        let clean = "s".repeat(CAP);
        let cut = format!("{}{marker}", "x".repeat(CAP - marker.len()));
        let (body, expected) = match ending {
            Ending::Held => (&cut, "<truncated>"),
            Ending::Complete => (&clean, clean.as_str()),
            Ending::Excess => (&cut, "response body exceeded 65536 bytes"),
        };
        let markers = [marker.as_str()];
        let (_socket, result) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(
                chunked_response(&listener, 400, body, ending),
                private_result(stream, &markers, &callbacks)
            )
        })
        .await
        .unwrap_or_else(|_| panic!("unbounded error body probe"));
        let error = result
            .error_message
            .unwrap_or_else(|| panic!("missing rejection"));
        assert!(
            error.contains(expected) && !error.contains("xxxx"),
            "wrong error body completion"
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
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = format!("http://{addr}");
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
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
