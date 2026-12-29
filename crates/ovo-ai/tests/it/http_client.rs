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

#[test]
fn rejected_proxy_configuration_has_no_public_cause() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    proptest::proptest!(|(marker in "[a-z]{1,64}")| {
        for proxy in [
            format!("http://user:{marker}@proxy.example:bad"),
            format!("private{marker}://proxy.example"),
        ] {
            let mut config = HttpClientConfig::default();
            config.env = Some(std::iter::once(("HTTP_PROXY".to_owned(), proxy.into())).collect());
            let client = HttpClient::new(config);
            let error = runtime.block_on(post_keyed(&client, "http://127.0.0.1:0")).expect_err("invalid proxy");
            proptest::prop_assert_eq!(error.to_string(), "proxy resolution failed");
            proptest::prop_assert!(std::error::Error::source(&error).is_none());
        }
    });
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

async fn post_with_retry_after(
    date: &str,
    expected_retries: u64,
) -> Result<reqwest::Response, SendError> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(503)
                .set_body_string("busy")
                .insert_header("retry-after", date),
        )
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(expected_retries)
        .mount(&server)
        .await;
    client()
        .post_json(
            &server.uri(),
            &json_body(),
            &[],
            &policy(1, None),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await
}

#[tokio::test]
async fn non_codex_retry_after_ignores_iso() {
    let response = post_with_retry_after("2099-01-01T00:00:00Z", 1).await;
    assert!(response.is_ok(), "{response:?}");
}

#[tokio::test]
async fn non_codex_retry_after_accepts_gmt_case_variants() {
    for zone in ["gmt", "GmT", "GMT"] {
        let date = format!("Thu, 01 Jan 2099 00:00:00 {zone}");
        let response = post_with_retry_after(&date, 0).await;
        assert!(
            matches!(&response, Err(SendError::Provider(error)) if error.retry_delay_cap.is_some()),
            "{date}: {response:?}"
        );
    }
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
    let err = client()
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
    assert!(matches!(err, SendError::Provider(_)), "{err:?}");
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

/// C5 — an invalid header value fails before any send. Neither component
/// of the rejected header belongs in the error.
#[tokio::test]
async fn invalid_header_value_fails_before_sending() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = HttpClient::new(HttpClientConfig::default());
    let name = format!("OvoPrivate{}", std::process::id());
    let result = client
        .post_json(
            &format!("{}/v1", server.uri()),
            &bytes::Bytes::from_static(b"{}"),
            &[(name.as_str(), "line1\nline2")],
            &RequestPolicy::default(),
            &CancellationToken::new(),
            &|| 0.5,
        )
        .await;
    let Err(error) = result else {
        panic!("invalid header must fail");
    };
    let message = error.to_string();
    assert!(!message.contains(&name));
    assert_eq!(message, "invalid request header value");
    assert!(
        matches!(error, SendError::InvalidHeaderValue),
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

#[test]
fn provider_error_redacts_before_both_truncation_limits() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    proptest::proptest!(proptest::test_runner::Config::with_cases(12), |(
        marker in "[A-Za-z0-9]{8,32}",
        name in "x-[a-z]{1,12}-(ApiKey|API-Key|Authorization|Cookie|Token-Id|Secret-Id)"
    )| {
        runtime.block_on(async {
            let key = format!("{marker}-suffix");
            let token = format!("OvoDynamic{}", std::process::id());
            let server = MockServer::start().await;
            for cap in [4000, ovo_ai::http::client::MAX_ERROR_BODY_BYTES] {
                let body = format!("{token}{}{key}", "-".repeat(cap - marker.len() - token.len()));
                let route = format!("/{cap}");
                Mock::given(path(route.clone())).and(header("authorization", format!("Bearer {key}")))
                    .and(header(name.as_str(), token.as_str()))
                    .respond_with(ResponseTemplate::new(407).set_body_string(body))
                    .expect(1).mount(&server).await;
                let err = client().post_json(&format!("{}{route}", server.uri()), &json_body(),
                    &[("Authorization", &format!("Bearer {key}")), (&name, &token)], &policy(0, None),
                    &CancellationToken::new(), &|| 0.5).await.expect_err("rejection");
                let debug = format!("{err:?}");
                assert!(!debug.contains(&marker));
                assert!(!debug.contains(&token));
                let SendError::Provider(error) = err else { panic!("expected provider rejection"); };
                assert_eq!(error.status, Some(407));
                assert!(error.message.starts_with("407:"));
            }
        });
    });
}

#[tokio::test]
async fn error_body_never_waits_for_a_byte_beyond_the_cap() {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;
    for length in [Some(CAP + 1), None, Some(CAP)] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("address"));
        let body = "x".repeat(CAP);
        let server = async {
            let (mut socket, _) = listener.accept().await.expect("accept");
            socket.read_exact(&mut [0; 4]).await.expect("request");
            let header = length.map_or_default(|n| format!("Content-Length: {n}\r\n"));
            socket
                .write_all(format!("HTTP/1.1 400 Bad Request\r\n{header}\r\n{body}").as_bytes())
                .await
                .expect("write");
            socket
        };
        let mut config = HttpClientConfig::default();
        config.idle_timeout = None;
        let client = HttpClient::new(config);
        // The server socket stays open until the client completes.
        let (_socket, result) = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            tokio::join!(server, post_keyed(&client, &url))
        })
        .await
        .expect("read beyond the error body budget");
        let Err(SendError::Provider(error)) = result else {
            panic!("provider failure")
        };
        assert_eq!(error.status, Some(400));
        assert_eq!(
            error.body.as_deref(),
            Some(if length == Some(CAP) {
                body.as_str()
            } else {
                "<truncated>"
            })
        );
    }
}

#[tokio::test]
async fn http_client_error_body_completion() {
    use std::time::Duration;

    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES as CAP;

    use super::provider_retry::{End, chunked};

    let full = "s".repeat(CAP);
    // A streaming consumer can take just the prefix without confirming EOF.
    let prefix_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let prefix_url = format!("http://{}", prefix_listener.local_addr().unwrap());
    let prefix = async {
        let mut response = post_keyed(&client(), &prefix_url).await.unwrap();
        let mut count = 0;
        while count < CAP {
            count += response.chunk().await.unwrap().unwrap().len();
        }
        assert_eq!(count, CAP);
    };
    let (prefix_socket, ()) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(chunked(prefix_listener, &full, End::Held, 200), prefix)
    })
    .await
    .expect("streaming prefix waited for EOF");
    drop(prefix_socket.unwrap());
    for (end, idle, cancel) in [
        (End::Held, None, false),
        (End::Held, Some(Duration::from_millis(100)), false),
        (End::Held, None, true),
        (End::Eof, None, false),
        (End::Excess, None, false),
    ] {
        let mut config = HttpClientConfig::default();
        config.idle_timeout = idle;
        let http = HttpClient::new(config);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let token = CancellationToken::new();
        let body = json_body();
        let policy = policy(0, None);
        // Do not advance the clock while reqwest is still waiting for
        // headers. Hold the observer until the server has sent the body.
        let received = std::sync::Arc::new(tokio::sync::Notify::new());
        let release = std::sync::Arc::new(tokio::sync::Notify::new());
        let headers = std::sync::Arc::clone(&received);
        let gate = std::sync::Arc::clone(&release);
        let observer: ovo_ai::http::client::ErrorResponseObserver =
            std::sync::Arc::new(move |status, _| {
                assert_eq!(status, 400);
                headers.notify_one();
                Box::pin(std::sync::Arc::clone(&gate).notified_owned())
            });
        let mut read = std::pin::pin!(http.post_json_with_error_observer(
            &url,
            &body,
            &[],
            &policy,
            &token,
            &|| 0.5,
            &observer
        ));
        let _socket = tokio::select! {
            socket = async {
                let socket = chunked(listener, &full, end, 400).await.unwrap();
                received.notified().await;
                socket
            } => socket,
            result = &mut read => panic!("request ended before body read: {result:?}"),
        };
        release.notify_one();
        if matches!(end, End::Held) {
            tokio::time::pause();
            let start = tokio::time::Instant::now();
            if cancel {
                assert!(
                    tokio::time::timeout(Duration::from_millis(500), &mut read)
                        .await
                        .is_err()
                );
                token.cancel();
            }
            let result = tokio::time::timeout(Duration::from_millis(1100), &mut read)
                .await
                .expect("unbounded EOF probe");
            let elapsed = start.elapsed();
            tokio::time::resume();
            match result {
                Err(SendError::Aborted) if cancel => (),
                Err(SendError::Request(error)) if error.is_timeout() => {
                    assert!(idle.is_some() && elapsed < Duration::from_secs(1));
                }
                Err(SendError::Provider(error)) => {
                    assert!(!cancel && idle.is_none());
                    assert!(elapsed >= Duration::from_secs(1));
                    assert_eq!(error.body.as_deref(), Some("<truncated>"));
                }
                other => panic!("wrong cap completion (idle={idle:?}, cancel={cancel}): {other:?}"),
            }
        } else {
            let Err(SendError::Provider(error)) =
                tokio::time::timeout(Duration::from_secs(2), read)
                    .await
                    .unwrap()
            else {
                panic!("expected rejection")
            };
            assert_eq!(
                error.body.as_deref(),
                Some(if matches!(end, End::Eof) {
                    &full
                } else {
                    "response body exceeded 65536 bytes"
                })
            );
        }
    }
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
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let url = format!("http://{address}/v1");
    drop(listener);
    let client = client();
    let err = client
        .post_json(
            &url,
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

    // Keep the request pinned in backoff until the server is listening.
    let retry = tokio::sync::Notify::new();
    let jitter = || {
        retry.notify_one();
        0.5
    };
    let observer: ovo_ai::http::client::ErrorResponseObserver =
        std::sync::Arc::new(|_, _| panic!("statusless failure invoked the observer"));
    let body = json_body();
    let policy = policy(1, None);
    let token = CancellationToken::new();
    let mut request = std::pin::pin!(client.post_json_with_error_observer(
        &url,
        &body,
        &[],
        &policy,
        &token,
        &jitter,
        &observer,
    ));
    tokio::select! {
        result = &mut request => panic!("no connection retry: {result:?}"),
        () = retry.notified() => {}
    }
    let retry_listener = tokio::net::TcpListener::bind(address)
        .await
        .unwrap()
        .into_std()
        .unwrap();
    let server = MockServer::builder().listener(retry_listener).start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    assert_eq!(request.await.unwrap().status(), 200);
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
#[tokio::test]
async fn http_error_status_is_u16() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429))
        .expect(1)
        .mount(&server)
        .await;
    let Err(SendError::Provider(error)) = post_keyed(&client(), &server.uri()).await else {
        panic!("expected HTTP rejection");
    };
    assert_eq!(error.status, Some(429u16));
}
