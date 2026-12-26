#![cfg(feature = "http")]
//! `HttpClient` against a `wiremock` server.
//!
//! parity: AI-HTTP-RETRY — exercises `provider_retry_decision` inside
//! `post_json` over a real socket (429+retry-after, give-up, cap).

use ovo_ai::http::client::{HttpClient, HttpClientConfig, RequestPolicy, SendError};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{body_bytes, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn client() -> HttpClient {
    HttpClient::new(HttpClientConfig::default())
}

fn policy(max_retries: u32, cap: Option<f64>) -> RequestPolicy {
    {
        let mut value = RequestPolicy::default();
        value.timeout = std::time::Duration::from_secs(5);
        value.max_retries = max_retries;
        value.max_retry_delay_ms = cap;
        value
    }
}

fn json_body() -> bytes::Bytes {
    ovo_ai::json::to_vec(&serde_json::json!({"model": "m", "n": 1}))
        .unwrap_or_else(|e| panic!("to_vec: {e:?}"))
        .into()
}

#[tokio::test]
async fn posts_headers_and_exact_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .and(header("x-auth", "k"))
        .and(header("content-type", "application/json"))
        .and(body_bytes(&*json_body()))
        .respond_with(ResponseTemplate::new(200).set_body_string("ok"))
        .expect(1)
        .mount(&server)
        .await;
    let response = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[("x-auth", "k")],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await;
    assert!(response.is_ok(), "{response:?}");
}

async fn post_keyed(client: &HttpClient, url: &str) -> Result<reqwest::Response, SendError> {
    let body = json_body();
    let policy = policy(0, None);
    let token = CancellationToken::new();
    client
        .post_json(
            url,
            &body,
            &[("api-key", "secret-key")],
            &policy,
            &token,
            &|| 0.5,
        )
        .await
}

fn assert_manual_redirect(result: Result<reqwest::Response, SendError>, phase: &str) {
    let Err(SendError::Provider(error)) = result else {
        panic!("api-key redirect must stay in-band {phase}: {result:?}");
    };
    assert_eq!(error.status, Some(307), "{phase}");
}

#[tokio::test]
async fn api_key_requests_do_not_follow_redirects() {
    let redirector = MockServer::start().await;
    let target = MockServer::start().await;
    for (source, destination, expect) in [
        ("/start-open", "/target-open", 1),
        ("/start-key", "/target-key", 2),
    ] {
        Mock::given(method("POST"))
            .and(path(source))
            .respond_with(
                ResponseTemplate::new(307)
                    .insert_header("location", format!("{}{destination}", target.uri())),
            )
            .expect(expect)
            .mount(&redirector)
            .await;
    }
    Mock::given(method("POST"))
        .and(path("/target-open"))
        .respond_with(ResponseTemplate::new(200).set_body_string("ok"))
        .expect(1)
        .mount(&target)
        .await;

    let client = client();
    let keyed_url = format!("{}/start-key", redirector.uri());
    assert_manual_redirect(
        post_keyed(&client, &keyed_url).await,
        "before an ordinary request",
    );

    let open = client
        .post_json(
            &format!("{}/start-open", redirector.uri()),
            &json_body(),
            &[("x-auth", "not-a-key-header")],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await;
    assert!(open.is_ok(), "ordinary request follows redirects: {open:?}");

    assert_manual_redirect(
        post_keyed(&client, &keyed_url).await,
        "after an ordinary request",
    );

    let target_paths: Vec<_> = target
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .map(|request| request.url.path().to_owned())
        .collect();
    assert_eq!(target_paths, ["/target-open"]);
}

#[tokio::test]
async fn retries_429_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after-ms", "1"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(200).set_body_string("ok"))
        .expect(1)
        .mount(&server)
        .await;
    let response = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(2, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await;
    assert!(response.is_ok(), "{response:?}");
}

#[tokio::test]
async fn gives_up_after_max_retries() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(500))
        .expect(2)
        .mount(&server)
        .await;
    let err = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(1, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert!(matches!(err, SendError::Provider(_)), "{err:?}");
}

#[tokio::test]
async fn cap_exceeded_is_provider_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "120"))
        .expect(1)
        .mount(&server)
        .await;
    let complete = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(2, Some(60_000.0)),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_cap(&complete);

    for end in [BodyEnd::Short, BodyEnd::Stalled] {
        short_cap_response(end, async |url, marker| {
            let signal = CancellationToken::new();
            let headers = std::sync::Arc::new(tokio::sync::Notify::new());
            let observed = std::sync::Arc::clone(&headers);
            let observer: ovo_ai::http::client::ErrorResponseObserver =
                std::sync::Arc::new(move |status, _| {
                    assert_eq!(status, 429);
                    observed.notify_one();
                    Box::pin(async {})
                });
            let request = async {
                client()
                    .post_json_with_error_observer(
                        &url,
                        &json_body(),
                        &[("api-key", &marker)],
                        &policy(2, Some(60_000.0)),
                        &signal,
                        &|| 0.5,
                        &observer,
                    )
                    .await
            };
            tokio::pin!(request);
            if matches!(end, BodyEnd::Stalled) {
                // Poll past the header callback into the pending body read before cancelling.
                tokio::select! {
                    biased;
                    _=&mut request=>panic!("stalled body settled before cancellation"),
                    ()=headers.notified()=>signal.cancel(),
                }
            }
            let err = request
                .await
                .err()
                .unwrap_or_else(|| panic!("expected failure"));
            assert!(!format!("{err:?} {err}").contains("partial-marker"));
            if matches!(end, BodyEnd::Stalled) {
                assert!(matches!(err, SendError::Aborted));
            } else {
                let provider = assert_cap(&err);
                assert_eq!(
                    provider.body.as_deref(),
                    Some("could not read response body")
                );
                assert!(provider.message.contains("could not read response body"));
            }
        })
        .await;
    }
}

fn assert_cap(error: &SendError) -> &ovo_ai::http::client::HttpError {
    let SendError::Provider(provider) = error else {
        panic!("lost provider error")
    };
    assert_eq!(provider.status, Some(429), "provider status lost");
    assert_eq!(
        provider.retry_delay_cap,
        Some(ovo_ai::http::client::RetryDelayCap {
            requested_ms: 120_000.0,
            max_ms: 60_000.0
        }),
        "must retain the rejected retry delay"
    );
    provider
}

#[derive(Clone, Copy)]
pub(super) enum BodyEnd {
    Short,
    Stalled,
}

pub(super) async fn short_cap_response(end: BodyEnd, call: impl AsyncFnOnce(String, String)) {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("address: {e}"));
    let marker = format!("partial-marker-{}", addr.port());
    let mut count = 0;
    let serve = async {
        loop {
            let (mut socket, _) = listener
                .accept()
                .await
                .unwrap_or_else(|e| panic!("accept: {e}"));
            count += 1;
            let mut reader = BufReader::new(&mut socket);
            let mut length = None;
            loop {
                let mut line = String::new();
                let n = reader
                    .read_line(&mut line)
                    .await
                    .unwrap_or_else(|e| panic!("headers: {e}"));
                assert_ne!(n, 0, "incomplete request headers");
                if line == "\r\n" {
                    break;
                }
                if let Some(size) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = Some(
                        size.trim()
                            .parse::<usize>()
                            .unwrap_or_else(|e| panic!("length: {e}")),
                    );
                }
            }
            let mut body = vec![0; length.unwrap_or_else(|| panic!("missing content length"))];
            reader
                .read_exact(&mut body)
                .await
                .unwrap_or_else(|e| panic!("body: {e}"));
            let reply = format!(
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 120\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{marker}"
            );
            socket
                .write_all(reply.as_bytes())
                .await
                .unwrap_or_else(|e| panic!("write: {e}"));
            if matches!(end, BodyEnd::Stalled) {
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        ()=serve=>unreachable!(),
        result=tokio::time::timeout(std::time::Duration::from_secs(3),call(format!("http://{addr}"),marker.clone()))=>result.unwrap_or_else(|e|panic!("client: {e}")),
    }
    assert_eq!(count, 1, "a capped request must not retry");
}

#[tokio::test]
async fn cancellation_during_backoff_aborts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "600"))
        .mount(&server)
        .await;
    let token = CancellationToken::new();
    let token2 = token.clone();
    let handle = tokio::spawn(async move {
        client()
            .post_json(
                &format!("{}/v1", server.uri()),
                &json_body(),
                &[],
                &policy(5, Some(0.0)),
                &token2,
                &|| 0.5,
            )
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    token.cancel();
    let err = handle
        .await
        .unwrap_or_else(|e| panic!("join: {e:?}"))
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert!(matches!(err, SendError::Aborted), "{err:?}");
}

/// Cancelling after the error headers arrived must also stop the final
/// error-body read; otherwise a stalled body can hold the request open for
/// the whole idle timeout (or forever when that timeout is disabled).
#[tokio::test]
async fn cancellation_aborts_a_stalled_error_body_read() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("listen: {e}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"))
        .port();
    let serve = tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let mut buf = [0_u8; 1024];
        let _read = socket.read(&mut buf).await;
        let _ignored = socket
            .write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n",
            )
            .await;
        std::future::pending::<()>().await;
    });
    let token = CancellationToken::new();
    let observer_token = token.clone();
    let observer: ovo_ai::http::client::ErrorResponseObserver = std::sync::Arc::new(move |_, _| {
        observer_token.cancel();
        Box::pin(async move {})
    });
    let mut config = HttpClientConfig::default();
    config.idle_timeout = None;
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        HttpClient::new(config).post_json_with_error_observer(
            &format!("http://127.0.0.1:{port}/v1"),
            &json_body(),
            &[],
            &policy(0, None),
            &token,
            &|| 0.5,
            &observer,
        ),
    )
    .await;
    serve.abort();
    let error = outcome
        .unwrap_or_else(|_| panic!("stalled error body outlived cancellation"))
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert!(matches!(error, SendError::Aborted), "{error:?}");
}

#[tokio::test]
async fn error_body_is_normalized() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": {"message": "bad request", "type": "invalid"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let err = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    let SendError::Provider(e) = err else {
        panic!("expected Provider, got {err:?}")
    };
    assert!(e.message.contains("bad request"), "{}", e.message);
    assert_eq!(e.status, Some(400));
}

/// C5 — an invalid header value fails before any send and never
/// leaks the value into the error.
#[tokio::test]
async fn invalid_header_value_fails_before_sending() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = HttpClient::new(HttpClientConfig::default());
    let result = client
        .post_json(
            &format!("{}/v1", server.uri()),
            &bytes::Bytes::from_static(b"{}"),
            &[("x-bad", "line1\nline2")],
            &RequestPolicy::default(),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await;
    let Err(error) = result else {
        panic!("invalid header must fail");
    };
    let message = error.to_string();
    assert!(
        message.contains("invalid request header value for x-bad"),
        "{message}"
    );
    assert!(
        matches!(error, SendError::InvalidHeaderValue { .. }),
        "typed variant: {error:?}"
    );
    assert!(!message.contains("line1"), "value must not leak: {message}");
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        0
    );
}

/// C3 — `idle_timeout` caps the read: a stalled response body errors
/// instead of hanging.
#[tokio::test]
async fn idle_timeout_aborts_a_stalled_body() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("listen: {e}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"))
        .port();
    let serve = tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        // Read the whole request (headers plus the 2-byte `{}` body)
        // before answering, so the client never sees a response to a
        // request it is still writing.
        let mut request = Vec::new();
        let mut buf = [0_u8; 1024];
        while request
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .is_none_or(|end| request.len() < end + 4 + 2)
        {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => request.extend_from_slice(&buf[..n]),
            }
        }
        let _ignored = socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nok\n\r\n")
            .await
            .ok();
        // Stall forever — the read timeout must kill the body read.
        std::future::pending::<()>().await;
    });
    let client = HttpClient::new({
        let mut value = HttpClientConfig::default();
        value.env = None;
        value.idle_timeout = Some(std::time::Duration::from_millis(200));
        value
    });
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.post_json(
            &format!("http://127.0.0.1:{port}/v1"),
            &bytes::Bytes::from_static(b"{}"),
            &[],
            &RequestPolicy::default(),
            &CancellationToken::new(),
            &|| 0.5,
        ),
    )
    .await;
    serve.abort();
    let response = result
        .unwrap_or_else(|_| panic!("guard timed out"))
        .unwrap_or_else(|e| panic!("post: {e}"));
    // Headers arrived — the stalled body must error under read_timeout.
    let body = tokio::time::timeout(std::time::Duration::from_secs(5), response.text()).await;
    let outcome = body.unwrap_or_else(|_| panic!("body guard timed out"));
    assert!(outcome.is_err(), "stalled body must error: {outcome:?}");
}

#[tokio::test]
async fn error_body_is_capped() {
    let server = MockServer::start().await;
    let big = "x".repeat(10 * 1024 * 1024);
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(500).set_body_string(big))
        .mount(&server)
        .await;
    let err = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    let SendError::Provider(http) = &err else {
        panic!("expected provider error: {err:?}");
    };
    assert!(
        http.body.as_ref().map_or(0, String::len) <= ovo_ai::http::client::MAX_ERROR_BODY_BYTES,
        "body len {:?} exceeds cap",
        http.body.as_ref().map(String::len)
    );
    assert!(!http.message.is_empty(), "message still formed");
}

#[tokio::test]
async fn small_json_error_body_is_unchanged() {
    let server = MockServer::start().await;
    let body = r#"{"error":{"message":"bad things","type":"invalid_request_error"}}"#;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(400).set_body_string(body))
        .mount(&server)
        .await;
    let err = client()
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    let SendError::Provider(http) = &err else {
        panic!("expected provider error: {err:?}");
    };
    assert_eq!(http.body.as_deref(), Some(body));
}

// D9: connect failure surfaces as a typed connect error, not "request failed".
#[tokio::test]
async fn connect_failure_is_a_connect_error() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap_or_else(|e| panic!("{e}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("{e}"))
        .port();
    drop(listener);
    let client = client();
    let err = client
        .post_json(
            &format!("http://127.0.0.1:{port}/v1"),
            &json_body(),
            &[],
            &policy(0, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_eq!(err.to_string(), "Connection error.");
    let mut depth = 0;
    let mut source = std::error::Error::source(&err);
    while let Some(s) = source {
        depth += 1;
        source = s.source();
    }
    assert!(depth > 0, "connect error must carry a source chain");
    assert!(
        matches!(err, SendError::Connect(_)),
        "typed connect error: {err:?}"
    );
}

// D9: a headers timeout surfaces as a typed timeout.
#[tokio::test]
async fn headers_timeout_is_a_timeout_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(200).set_delay(std::time::Duration::from_secs(2)))
        .mount(&server)
        .await;
    let client = client();
    let err = client
        .post_json(
            &format!("{}/v1", server.uri()),
            &json_body(),
            &[],
            &{
                let mut value = RequestPolicy::default();
                value.timeout = std::time::Duration::from_millis(50);
                value.max_retries = 0;
                value.max_retry_delay_ms = None;
                value
            },
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_eq!(err.to_string(), "Request timed out.");
    assert!(
        matches!(err, SendError::Timeout { .. }),
        "typed timeout error: {err:?}"
    );
}

// D16: SseStreamError Display is human text, not Debug.
#[test]
fn sse_stream_error_display_is_human() {
    use ovo_ai::http::sse::SseStreamError;
    let error: SseStreamError<std::io::Error> =
        SseStreamError::Source(std::io::Error::other("boom"));
    assert_eq!(error.to_string(), "SSE byte stream failed: boom");
    assert!(std::error::Error::source(&error).is_some());
    let cap: SseStreamError<std::io::Error> =
        SseStreamError::Limit(ovo_ai::http::sse::SseCapError::LineTooLong { limit: 16 });
    assert!(cap.to_string().contains("16"));
    assert!(std::error::Error::source(&cap).is_some());
}

// D15: HttpError status is a u16.
#[test]
fn http_error_status_is_u16() {
    let error = ovo_ai::http::client::HttpError {
        message: String::from("x"),
        status: Some(429u16),
        body: None,
        content_type: None,
        retry_delay_cap: None,
    };
    assert_eq!(error.status, Some(429));
}
