//! Observe the public stream and both callbacks across the same loopback exchanges.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
use ovo_ai::api::google_vertex::GoogleVertexApi;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::file_read::NoFileRead;
use ovo_ai::http::client::{HttpClient, MAX_ERROR_BODY_BYTES as CAP};
use ovo_ai::options::{ResponseMetadata, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::retry::is_retryable_assistant_error;
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::Model;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Api {
    Anthropic,
    Gemini,
    Vertex,
}

pub(super) const GOOGLE: [Api; 2] = [Api::Gemini, Api::Vertex];

impl Api {
    const fn key_header(self) -> &'static str {
        match self {
            Self::Anthropic => "x-api-key",
            Self::Gemini | Self::Vertex => "x-goog-api-key",
        }
    }

    fn start(self, url: &str, options: StreamOptions) -> AssistantStream {
        let http = Arc::new(HttpClient::default());
        let (id, api_name, provider, api): (_, _, _, Box<dyn ChatApi>) = match self {
            Self::Anthropic => (
                "claude-test",
                "anthropic-messages",
                "anthropic",
                Box::new(AnthropicMessagesApi::new(http)),
            ),
            Self::Gemini => (
                "gemini-2.5-flash",
                "google-generative-ai",
                "google",
                Box::new(GoogleGenerativeAiApi::new(http)),
            ),
            Self::Vertex => (
                "gemini-2.5-flash",
                "google-vertex",
                "google-vertex",
                Box::new(GoogleVertexApi::new(
                    http,
                    Arc::new(MapEnv::new([])),
                    Arc::new(NoFileRead),
                )),
            ),
        };
        let model: Model = serde_json::from_value(json!({
            "id": id,
            "name": id,
            "api": api_name,
            "provider": provider,
            "baseUrl": url,
            "reasoning": true,
            "input": ["text", "image"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 200_000,
            "maxTokens": 8192,
        }))
        .unwrap_or_else(|e| panic!("model: {e}"));
        let context: Context = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi", "timestamp": 0}],
        }))
        .unwrap_or_else(|e| panic!("context: {e}"));
        api.stream(&model, normalize_context(&context), options)
    }
}

#[derive(Default)]
pub(super) struct Observations {
    pub responses: Vec<ResponseMetadata>,
    pub events: Vec<Value>,
}

#[derive(Clone, Copy)]
pub(super) enum End {
    Close,
    Hold,
    Cancel,
}

#[derive(Clone, Copy)]
pub(super) struct Reply<'a> {
    pub end: End,
    pub status: &'a str,
    pub headers: &'a str,
    pub body: &'a str,
}

impl<'a> Reply<'a> {
    pub(super) const fn sse(body: &'a str) -> Self {
        Self {
            end: End::Close,
            status: "200 OK",
            headers: "Content-Type: text/event-stream\r\n",
            body,
        }
    }

    pub(super) const fn json(body: &'a str) -> Self {
        Self {
            end: End::Close,
            status: "429 Busy",
            headers: "Content-Type: application/json\r\n",
            body,
        }
    }
}

fn private_json(value: &impl serde::Serialize, forbidden: &[&str]) {
    let text = ovo_ai::json::to_string(value).unwrap_or_else(|e| panic!("serialization: {e}"));
    private(&text, forbidden);
}

fn private(text: &str, forbidden: &[&str]) {
    assert!(
        !forbidden.iter().any(|form| text.contains(form)),
        "credential published"
    );
}

pub(super) async fn private_result(
    mut stream: AssistantStream,
    forbidden: &[&str],
) -> AssistantMessage {
    let check = |message: &AssistantMessage| {
        private(&format!("{message:?}"), forbidden);
        let transcript = Message::Assistant(Box::new(message.clone()));
        private_json(&transcript, forbidden);
    };
    let mut terminals = 0;
    check(stream.partial());
    while let Some(event) = stream.next().await {
        private(&format!("{event:?}"), forbidden);
        private_json(&event, forbidden);
        check(stream.partial());
        if matches!(
            event,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        ) {
            terminals += 1;
        }
    }
    assert_eq!(terminals, 1, "one terminal event");
    let result = stream.result().await;
    check(&result);
    result
}

pub(super) async fn exchange(
    api: Api,
    key: &str,
    reply: Reply<'_>,
    forbidden: &[&str],
) -> (AssistantMessage, Observations) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("address: {e}"))
    );
    let signal = CancellationToken::new();
    let mut options = StreamOptions::default();
    options.signal = Some(signal.clone());
    options.max_retries = Some(0);
    options.api_key = Some("replaced".into());
    options.headers = Some(
        [
            (api.key_header().to_owned(), json!(key)),
            (
                "authorization".into(),
                json!(format!("Bearer {}", bearer(key))),
            ),
        ]
        .into_iter()
        .collect(),
    );
    let observations = Arc::new(Mutex::new(Observations::default()));
    let callbacks = Arc::clone(&observations);
    options.on_response = Some(Arc::new(move |metadata, _| {
        callbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .responses
            .push(metadata.clone());
        Box::pin(async {})
    }));
    let hooks = Arc::clone(&observations);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .events
            .push(event.clone());
        Box::pin(async {})
    }));
    let server = async {
        let (mut socket, _) = listener.accept().await?;
        let mut request = Vec::new();
        let end = loop {
            assert!(
                socket.read_buf(&mut request).await? > 0,
                "incomplete request"
            );
            if let Some(position) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                break position + 4;
            }
        };
        let headers = std::str::from_utf8(&request[..end])
            .unwrap_or_else(|e| panic!("request encoding: {e}"));
        assert!(
            headers
                .lines()
                .any(|line| line == format!("{}: {key}", api.key_header())),
            "effective key absent on wire"
        );
        assert!(
            headers
                .lines()
                .any(|line| line == format!("authorization: Bearer {}", bearer(key))),
            "effective bearer absent on wire"
        );
        let length: usize = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("missing request length"));
        while request.len() < end + length {
            assert!(socket.read_buf(&mut request).await? > 0, "incomplete body");
        }
        let response = format!(
            "HTTP/1.1 {}\r\nConnection: close\r\n{}\r\n{}",
            reply.status, reply.headers, reply.body
        );
        socket.write_all(response.as_bytes()).await?;
        match reply.end {
            End::Close => socket.shutdown().await?,
            End::Hold => (),
            End::Cancel => signal.cancel(),
        }
        Ok::<_, std::io::Error>(socket)
    };
    let stream = api.start(&url, options);
    let (socket, result) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(server, private_result(stream, forbidden))
    })
    .await
    .unwrap_or_else(|_| panic!("expected one request and terminal"));
    drop(socket.unwrap_or_else(|e| panic!("loopback: {e}")));
    let observed = std::mem::take(
        &mut *observations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for response in &observed.responses {
        private(&format!("{response:?}"), forbidden);
        private_json(&response.headers, forbidden);
    }
    private(&format!("{:?}", observed.events), forbidden);
    private_json(&observed.events, forbidden);
    (result, observed)
}

fn bearer(key: &str) -> String {
    format!("Other{}", key.chars().rev().collect::<String>())
}

pub(super) async fn http_error(api: Api) {
    let key = marker();
    let token = bearer(&key);
    let body =
        json!({"error":{"message":format!("overloaded {key} {token}"),"detail":42}}).to_string();
    let headers = format!("Content-Type: application/json; echo={token}\r\nX-Trace: {key}\r\n");
    let (result, observed) = exchange(
        api,
        &key,
        Reply {
            headers: &headers,
            ..Reply::json(&body)
        },
        &[&key, &token],
    )
    .await;
    assert!(
        is_retryable_assistant_error(&result),
        "overload classification"
    );
    assert!(
        result
            .error_message
            .is_some_and(|e| e.contains("overloaded <redacted> <redacted>")),
        "SDK message"
    );
    assert_eq!(observed.responses.len(), 1, "one HTTP error");
    if api == Api::Anthropic {
        assert_eq!(
            observed.responses[0].headers["content-type"], "application/json; echo=<redacted>",
            "MIME parameter"
        );
    } else {
        assert!(
            observed.responses[0].headers.is_empty(),
            "SDK status headers"
        );
        let (_, malformed) = exchange(
            api,
            &key,
            Reply {
                headers: &headers,
                ..Reply::json("not JSON")
            },
            &[&key, &token],
        )
        .await;
        assert!(
            malformed.responses[0].headers.is_empty(),
            "conversion failure transport observation"
        );
    }
}

pub(super) async fn stream_error(api: Api) {
    for key in [marker(), "overloaded".to_owned()] {
        let token = bearer(&key);
        let body = if api == Api::Anthropic {
            format!("event: error\ndata: busy {key} {token}\n\n")
        } else {
            format!(
                "data: {}\n\n",
                json!({"error":{"code":400, "status":key, "message":token}})
            )
        };
        let (result, _) = exchange(api, &key, Reply::sse(&body), &[&key, &token]).await;
        if key == "overloaded" {
            assert!(
                is_retryable_assistant_error(&result),
                "original SSE classification"
            );
        }
        assert!(
            result
                .error_message
                .is_some_and(|e| e.contains("<redacted>")),
            "SSE display"
        );
    }
}

pub(super) async fn stream_metadata(api: Api) {
    let key = marker();
    let token = bearer(&key);
    let stop = format!("unknown-{key}");
    let body = if api == Api::Anthropic {
        let start = json!({"type":"message_start","message":{"id":key,"model":token,"extra":{(key.as_str()):token,"clean":42}}});
        let delta = json!({"type":"message_delta","delta":{"stop_reason":stop,"data":key}});
        format!("event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {delta}\n\n")
    } else {
        let first = json!({"responseId":key,"modelVersion":token,"promptFeedback":{"clean":42,(key.as_str()):token,"sdkHttpResponse":{"headers":{(key.to_ascii_lowercase()):key}}}});
        let last = json!({"candidates":[{"finishReason":stop,"content":{"parts":[{"data":key}]}}]});
        format!("data: {first}\n\ndata: {last}\n\n")
    };
    let lower = key.to_ascii_lowercase();
    let (result, observed) = exchange(api, &key, Reply::sse(&body), &[&key, &token, &lower]).await;
    assert_eq!(
        result.response_id.as_deref(),
        Some("<redacted>"),
        "response id"
    );
    assert_eq!(
        result.raw_stop_reason.as_deref(),
        Some("unknown-<redacted>"),
        "raw stop"
    );
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unhandled stop reason: unknown-<redacted>"),
        "stop mapping"
    );
    assert_eq!(observed.events.len(), 2, "both provider hooks");
    let first = &observed.events[0];
    if api == Api::Anthropic {
        assert_eq!(
            result.response_model.as_deref(),
            Some("<redacted>"),
            "model id"
        );
        assert_eq!(first["message"]["extra"]["clean"], 42, "clean sibling");
    } else {
        assert_eq!(first["modelVersion"], "<redacted>", "model version");
        assert_eq!(first["promptFeedback"]["clean"], 42, "clean sibling");
    }
    let generated = if api == Api::Anthropic {
        let block = json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":key}});
        format!(
            "event: content_block_start\ndata: {block}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\"}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n"
        )
    } else {
        format!(
            "data: {}\n\n",
            json!({"candidates":[{"content":{"parts":[{"text":key}]},"finishReason":"STOP"}]})
        )
    };
    // Replay the very same generated bytes with and without a matching
    // credential. Anthropic text, including its initial block, is public.
    let clean_key = if api == Api::Anthropic {
        let (masked, hooks) = exchange(api, &key, Reply::sse(&generated), &[&key]).await;
        assert_eq!(
            json!(masked)["content"][0]["text"],
            "<redacted>",
            "initial block echo"
        );
        assert_eq!(
            hooks.events[0]["content_block"]["text"], "<redacted>",
            "initial hook echo"
        );
        marker()
    } else {
        key.clone()
    };
    let (answer, hooks) = exchange(api, &clean_key, Reply::sse(&generated), &[]).await;
    assert_eq!(
        json!(answer)["content"][0]["text"],
        key,
        "generated content"
    );
    assert!(
        hooks.events[0].to_string().contains(&key),
        "generated hook content"
    );
}

pub(super) fn marker() -> String {
    format!("MiXeD{}", uuid::Uuid::new_v4().simple())
}

pub(super) async fn boundary(api: Api) {
    let key = marker();
    let clean = format!("{}end", "c".repeat(CAP - 3));
    let (message, _) = exchange(
        api,
        &key,
        Reply {
            headers: "",
            ..Reply::json(&clean)
        },
        &[&key],
    )
    .await;
    let text = message
        .error_message
        .unwrap_or_else(|| panic!("missing complete error"));
    if api == Api::Anthropic {
        assert!(text == format!("429 {clean}"), "clean error body");
    } else {
        let parsed: Value =
            ovo_ai::json::from_str(&text).unwrap_or_else(|e| panic!("synthetic status: {e}"));
        assert!(parsed["error"]["message"] == clean, "clean error body");
    }
    let overflow = format!("{clean}x");
    let chunked = format!("{CAP:x}\r\n{clean}\r\n1\r\nx\r\n0\r\n\r\n");
    for (body, encoding) in [(overflow, ""), (chunked, "Transfer-Encoding: chunked\r\n")] {
        let headers = format!("{encoding}X-Transport: {key}\r\nContent-Type: application/json\r\n");
        let (result, observed) = exchange(
            api,
            &key,
            Reply {
                headers: &headers,
                ..Reply::json(&body)
            },
            &[&key, "cccccc"],
        )
        .await;
        assert!(
            result
                .error_message
                .is_some_and(|e| e.contains("response body exceeded 65536 bytes")),
            "overflow notice"
        );
        assert!(
            observed.responses[0].headers.is_empty(),
            "transport observation"
        );
    }
}

pub(super) async fn cuts(api: Api, disconnected: bool) {
    let prefix = marker();
    let key = format!("{prefix}% +\"\\z");
    let form = url::form_urlencoded::byte_serialize(key.as_bytes()).collect::<String>();
    let escaped = json!(key).to_string();
    let escaped = &escaped[1..escaped.len() - 1];
    let headers = if disconnected {
        "Content-Length: 65537\r\n"
    } else {
        ""
    };
    let mut probes = Vec::new();
    for spelling in [&key, &form, escaped] {
        for cut in prefix.len()..spelling.len() {
            let incomplete = format!("{}{}", "p".repeat(CAP - cut), &spelling[..cut]);
            if disconnected {
                probes.push((incomplete, End::Close));
            } else {
                probes.push((format!("{incomplete}{}", &spelling[cut..]), End::Close));
                probes.push((incomplete, End::Hold));
            }
        }
    }
    if !disconnected {
        probes.push((
            format!("{}{prefix}", "p".repeat(CAP - prefix.len())),
            End::Cancel,
        ));
    }
    futures::stream::iter(probes)
        .for_each_concurrent(12, |(body, end)| {
            let key = &key;
            let prefix = &prefix;
            async move {
                let reply = Reply {
                    end,
                    headers,
                    ..Reply::json(&body)
                };
                let (result, _) = exchange(api, key, reply, &[prefix, "pppppp"]).await;
                let error = result
                    .error_message
                    .unwrap_or_else(|| panic!("missing cut error"));
                match end {
                    End::Cancel => assert_eq!(
                        result.stop_reason,
                        ovo_ai::types::content::StopReason::Aborted,
                        "cancelled read"
                    ),
                    End::Hold => assert!(error.contains("<truncated>"), "unconfirmed EOF"),
                    End::Close if disconnected => {
                        assert!(error.contains("HTTP request failed"), "disconnect");
                    }
                    End::Close => assert!(
                        error.contains("response body exceeded 65536 bytes"),
                        "overflow"
                    ),
                }
            }
        })
        .await;
}

pub(super) async fn header_names(api: Api) {
    let key = marker();
    let lower = key.to_ascii_lowercase();
    let echo = format!("X-{key}: unrelated\r\nX-Control: {lower}\r\n");
    let observed = header_projection(api, &key, &echo, &[&key]).await;
    assert!(
        observed.keys().all(|name| !name.contains(&lower)),
        "normalized header name"
    );
    assert_eq!(observed["x-control"], lower, "values are case sensitive");
}

pub(super) async fn fetch_bytes(api: Api) {
    let key = format!("{}é", marker());
    let projected = format!("{}Ã©", key.trim_end_matches('é'));
    let echo = format!("X-Echo: before {key}\r\nX-Control: café\r\n");
    let observed = header_projection(api, &key, &echo, &[&key, &projected]).await;
    assert_eq!(observed["x-echo"], "before <redacted>", "byte-string echo");
    assert_eq!(observed["x-control"], "cafÃ©", "byte-string control");
}

async fn header_projection(
    api: Api,
    key: &str,
    echo: &str,
    forbidden: &[&str],
) -> serde_json::Map<String, Value> {
    let headers = format!(
        "{echo}X-Repeat: first\r\nX-Repeat: second\r\nSet-Cookie: a=1\r\nSet-Cookie: b=2\r\n"
    );
    let error = Reply {
        end: End::Close,
        status: "429 Busy",
        headers: &headers,
        body: "overloaded",
    };
    let (_, rejected) = exchange(api, key, error, forbidden).await;
    assert_eq!(rejected.responses.len(), 1, "rejection observed");
    let response = &rejected.responses[0];
    assert_eq!(response.status, 429, "rejection status");
    if api != Api::Anthropic {
        assert!(response.headers.is_empty(), "SDK status headers");
    }
    let body = if api == Api::Anthropic {
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
    } else {
        "data: {\"responseId\":\"ok\"}\n\ndata: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\n"
    };
    let success = Reply {
        headers: &headers,
        ..Reply::sse(body)
    };
    let (_, observed) = exchange(api, key, success, forbidden).await;
    assert_eq!(observed.responses.len(), 1, "success observed");
    let projected = &observed.responses[0].headers;
    assert_eq!(projected["x-repeat"], "first, second", "coalesced header");
    assert_eq!(projected["set-cookie"], "b=2", "last cookie");
    if api == Api::Anthropic {
        assert_eq!(response.headers, *projected, "identical header projection");
    } else {
        assert_eq!(observed.events.len(), 2, "SDK chunks");
        for event in observed.events {
            assert_eq!(
                event["sdkHttpResponse"]["headers"].as_object(),
                Some(projected),
                "hook headers"
            );
        }
    }
    projected.clone()
}

#[tokio::test]
async fn anthropic_status_framing_preserves_clean_diagnostics() {
    let body = r#"{"error":{"message":"overloaded","detail":42}}"#;
    for key in [r#"429 {\""#, "429"] {
        let (message, _) = exchange(Api::Anthropic, key, Reply::json(body), &[]).await;
        assert!(is_retryable_assistant_error(&message));
        assert_eq!(message.error_message, Some(format!("429 {body}")));
    }
}

#[tokio::test]
async fn google_status_framing_preserves_clean_diagnostics() {
    let body =
        r#"{"error":{"code":503,"status":"UNAVAILABLE","message":"overloaded","detail":42}}"#;
    let sse = format!("data: {body}\n\n");
    for api in GOOGLE {
        for key in [r#"got status: UNAVAILABLE. {\""#, "got status:"] {
            let (message, _) = exchange(api, key, Reply::sse(&sse), &[]).await;
            assert!(is_retryable_assistant_error(&message));
            assert_eq!(
                message.error_message,
                Some(format!("got status: UNAVAILABLE. {body}"))
            );
        }
        // Redacting a colliding JSON key must not drop the clean status framing.
        for key in ["error", "status"] {
            let (message, _) = exchange(api, key, Reply::sse(&sse), &[]).await;
            assert!(is_retryable_assistant_error(&message));
            let text = message.error_message.expect("SSE error");
            assert!(
                text.starts_with("got status: UNAVAILABLE. {"),
                "unexpected framing for key {key}: {text}"
            );
            assert!(text.contains(r#""message":"overloaded""#));
            assert!(text.contains(r#""detail":42"#));
        }
    }
}

#[tokio::test]
async fn diagnostic_framing_is_not_an_echo() {
    let clean = marker();
    let sse = format!("event: message_start\ndata: broken {clean}");
    let incomplete = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"m\",\"usage\":{}}}\n\n";
    for (key, reply) in [
        ("429", Reply::json("overloaded")),
        ("429", Reply::json(r#"{"message":"overloaded"}"#)),
        ("Could not parse Anthropic SSE event", Reply::sse(&sse)),
        ("message_stop", Reply::sse(incomplete)),
    ] {
        let (control, _) = exchange(Api::Anthropic, &marker(), reply, &[]).await;
        let (actual, _) = exchange(Api::Anthropic, key, reply, &[]).await;
        assert_eq!(actual.error_message, control.error_message);
    }
    let overflow = "c".repeat(CAP + 1);
    for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
        let reply = Reply {
            headers: "",
            ..Reply::json(&overflow)
        };
        let (control, _) = exchange(api, &marker(), reply, &[]).await;
        let (actual, _) = exchange(api, "65536", reply, &[]).await;
        assert_eq!(actual.error_message, control.error_message);
    }
    let transformed = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"input_transformations\":[{\"path\":\"safe\"}]}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );
    let (message, _) = exchange(
        Api::Anthropic,
        "anthropic_input_transformations",
        Reply::sse(transformed),
        &[],
    )
    .await;
    let diagnostics = message.diagnostics.expect("transformation diagnostic");
    assert_eq!(diagnostics[0].kind, "anthropic_input_transformations");
    assert_eq!(
        diagnostics[0].details.as_ref().expect("details")["transformations"],
        json!([{"path": "safe"}])
    );
}

#[tokio::test]
async fn stop_framing_is_distinct_from_the_reported_reason() {
    let unknown = marker();
    for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
        let known = if api == Api::Anthropic {
            "sensitive"
        } else {
            "SAFETY"
        };
        for (reason, label) in [
            (known, "Provider stopped with"),
            (unknown.as_str(), "Unhandled stop reason"),
        ] {
            let body = if api == Api::Anthropic {
                format!(
                    "event: message_delta\ndata: {}\n\n",
                    json!({"type":"message_delta","delta":{"stop_reason":reason}})
                )
            } else {
                format!(
                    "data: {}\n\n",
                    json!({"candidates":[{"finishReason":reason}]})
                )
            };
            for (key, expected) in [(label, reason), (reason, "<redacted>")] {
                let (message, _) = exchange(api, key, Reply::sse(&body), &[]).await;
                assert_eq!(message.raw_stop_reason.as_deref(), Some(expected));
                assert_eq!(message.error_message, Some(format!("{label}: {expected}")));
            }
        }
    }
}

#[tokio::test]
async fn diagnostic_framing_preserves_siblings_of_escaped_echoes() {
    let prefix = marker();
    let key = format!(r"{prefix}\\nend");
    let body = json!({"error":{"message":format!("{prefix}\nend"),"detail":42}}).to_string();
    for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
        let (message, _) = exchange(api, &key, Reply::json(&body), &[&prefix]).await;
        assert!(
            message
                .error_message
                .expect("error")
                .ends_with(r#"{"error":{"message":"<redacted>","detail":42}}"#)
        );
    }
}

#[tokio::test]
async fn google_diagnostic_framing_keeps_synthetic_fields() {
    for api in GOOGLE {
        let reply = Reply {
            headers: "",
            ..Reply::json("overloaded 429")
        };
        let (message, _) = exchange(api, "429", reply, &[]).await;
        let body: Value =
            ovo_ai::json::from_str(&message.error_message.expect("HTTP error")).expect("JSON");
        assert_eq!(body["error"]["code"], 429);
        assert_eq!(body["error"]["message"], "overloaded <redacted>");
        let clean_reply = Reply {
            headers: "",
            ..Reply::json("overloaded")
        };
        for key in ["error", "message", "code", "status"] {
            let (synthetic, _) = exchange(api, key, clean_reply, &[]).await;
            let parsed: Value =
                ovo_ai::json::from_str(&synthetic.error_message.expect("synthetic")).expect("JSON");
            assert_eq!(parsed["error"]["code"], 429);
            assert_eq!(parsed["error"]["message"], "overloaded");
            assert_eq!(parsed["error"]["status"], "Busy");
        }
        let sse = "data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\",\"blockReasonMessage\":\"prompt blocked\"}}\n\n";
        let (blocked, _) = exchange(api, "prompt blocked", Reply::sse(sse), &[]).await;
        assert!(
            blocked
                .error_message
                .expect("block")
                .ends_with(" prompt blocked: SAFETY. <redacted>")
        );
        let (incomplete, _) = exchange(api, "Incomplete", Reply::sse("data: {partial"), &[]).await;
        assert_eq!(
            incomplete.error_message.as_deref(),
            Some("Incomplete JSON segment at the end")
        );
    }
}

#[tokio::test]
async fn numeric_echoes_crossing_u64_stay_private() {
    let mut cases = vec![
        (
            ((1u128 << 53) + 1).to_string(),
            "9007199254740992".to_owned(),
        ),
        (
            ((1u128 << 64) + 1).to_string(),
            "18446744073709552000".to_owned(),
        ),
    ];
    for magnitude in [21, 40, 100, 308] {
        cases.push((
            format!("1{}1", "0".repeat(magnitude - 1)),
            format!("1e+{magnitude}"),
        ));
    }
    for (exact, rounded) in cases {
        for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
            for echo in [&exact, &rounded] {
                let body = format!(
                    r#"{{"error":{{"code":429,"status":"overloaded","echo":{echo},"detail":42}}}}"#
                );
                let sse = format!("data: {body}\n\n");
                let mut replies = vec![Reply::json(&body)];
                if api != Api::Anthropic {
                    replies.push(Reply::sse(&sse));
                }
                for reply in replies {
                    let (result, _) = exchange(api, &exact, reply, &[&exact, &rounded]).await;
                    assert!(is_retryable_assistant_error(&result));
                    let error = result.error_message.expect("error");
                    let parsed: Value =
                        ovo_ai::json::from_str(&error[error.find('{').expect("SDK JSON")..])
                            .expect("valid SDK JSON");
                    assert_eq!(parsed["error"]["detail"], 42);
                    assert_eq!(parsed["error"]["echo"], "<redacted>");
                }
            }
        }
    }
}
