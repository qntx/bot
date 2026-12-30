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
use ovo_testkit::support::vector;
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

    fn start(self, url: String, options: StreamOptions) -> AssistantStream {
        let http = Arc::new(HttpClient::default());
        let (name, api): (_, Box<dyn ChatApi>) = match self {
            Self::Anthropic => ("anthropic", Box::new(AnthropicMessagesApi::new(http))),
            Self::Gemini => ("google", Box::new(GoogleGenerativeAiApi::new(http))),
            Self::Vertex => (
                "vertex",
                Box::new(GoogleVertexApi::new(
                    http,
                    Arc::new(MapEnv::new([])),
                    Arc::new(NoFileRead),
                )),
            ),
        };
        let fixture = vector(&format!("vectors/ai/{name}-stream.json"));
        let mut model: Model = serde_json::from_value(fixture["model"].clone())
            .unwrap_or_else(|e| panic!("model: {e}"));
        let context: Context = serde_json::from_value(fixture["context"].clone())
            .unwrap_or_else(|e| panic!("context: {e}"));
        model.base_url = url;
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

pub(super) struct Reply<'a> {
    pub end: End,
    pub status: &'a str,
    pub headers: &'a str,
    pub body: &'a [u8],
}

impl<'a> Reply<'a> {
    pub(super) fn sse(body: &'a (impl AsRef<[u8]> + ?Sized)) -> Self {
        Self {
            end: End::Close,
            status: "200 OK",
            headers: "Content-Type: text/event-stream\r\n",
            body: body.as_ref(),
        }
    }

    pub(super) const fn json(body: &'a str) -> Self {
        Self {
            end: End::Close,
            status: "429 Busy",
            headers: "Content-Type: application/json\r\n",
            body: body.as_bytes(),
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
            "HTTP/1.1 {}\r\nConnection: close\r\n{}\r\n",
            reply.status, reply.headers
        );
        socket.write_all(response.as_bytes()).await?;
        socket.write_all(reply.body).await?;
        match reply.end {
            End::Close => socket.shutdown().await?,
            End::Hold => (),
            End::Cancel => signal.cancel(),
        }
        Ok::<_, std::io::Error>(socket)
    };
    let stream = api.start(url, options);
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
        assert_eq!(
            malformed.responses[0].headers["x-trace"], "<redacted>",
            "conversion failure"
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
    let malformed = json!({"type":"text","text":{"sdkHttpResponse":{"headers":{(key.to_ascii_lowercase()):token}}}});
    let body = if api == Api::Anthropic {
        let start = json!({"type":"message_start","message":{"id":key,"model":token,"content":[malformed],"extra":{(key.as_str()):token,"clean":42}}});
        let delta = json!({"type":"message_delta","delta":{"stop_reason":stop,"data":key}});
        format!("event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {delta}\n\n")
    } else {
        let first = json!({"responseId":key,"modelVersion":token,"promptFeedback":{"clean":42,(key.as_str()):token,"sdkHttpResponse":{"headers":{(key.to_ascii_lowercase()):key}}}});
        let last = json!({"candidates":[{"finishReason":stop,"content":{"parts":[{"data":key},malformed]}}]});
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
    let (answer, hooks) = exchange(api, &key, Reply::sse(&generated), &[]).await;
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
        assert_eq!(
            observed.responses[0].headers.get("x-transport"),
            Some(&json!("<redacted>")),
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
        body: b"overloaded",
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
async fn publication_eof_adjacent_unicode_escapes() {
    let prefix = marker();
    let key = format!("{prefix}é🦀tail");
    for escapes in [r"\u00e9\ud83e\udd80", r"\\u00E9\\uD83E\\uDD80"] {
        for cut in 0..=escapes.len() {
            for start in [
                "event: error\ndata: overloaded ",
                "event: message_start\ndata: {\"id\":\"",
            ] {
                let body = format!("{start}{prefix}{}", &escapes[..cut]);
                let (message, _) =
                    exchange(Api::Anthropic, &key, Reply::sse(&body), &[&prefix]).await;
                let error = message.error_message.expect("EOF diagnostic");
                assert!(error.contains("<redacted>"));
            }
        }
    }
}

#[tokio::test]
async fn publication_eof_parsed_scalar() {
    for digits in [
        ((1u128 << 53) + 1).to_string(),
        ((1u128 << 100) + 1).to_string(),
    ] {
        let prefix = &digits[..digits.len() - 1];
        let number: Value = ovo_ai::json::from_str(prefix).expect("number");
        let rounded = ovo_ai::json::to_string(&number).expect("JS number");
        let body = format!("event: message_start\ndata: {prefix}");
        let (_, hooks) = exchange(
            Api::Anthropic,
            &digits,
            Reply::sse(&body),
            &[prefix, &rounded],
        )
        .await;
        assert_eq!(hooks.events, [json!("<redacted>")]);
        for (key, ending) in [(marker(), ""), (digits.clone(), "\n\n")] {
            let complete = format!("{body}{ending}");
            let (_, observed) = exchange(Api::Anthropic, &key, Reply::sse(&complete), &[]).await;
            assert_eq!(observed.events.as_slice(), std::slice::from_ref(&number));
        }
    }
}

#[tokio::test]
async fn publication_anthropic_misplaced_content() {
    let key = marker();
    for event in [
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn","type":"text_delta","text":key}}),
        json!({"type":"message_start","message":{"content":[{"type":"text","text":key}]}}),
        json!({"type":"content_block_start","content_block":[{"type":"text","text":key}]}),
        json!({"type":"content_block_delta","delta":{"type":"text","text":key}}),
        json!({"type":"message_delta","candidates":[{"content":{"parts":[{"text":key}]}}]}),
    ] {
        let body = format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().expect("kind")
        );
        let (_, observed) = exchange(Api::Anthropic, &key, Reply::sse(&body), &[&key]).await;
        assert_eq!(observed.events.len(), 1);
    }
}

#[tokio::test]
async fn publication_google_malformed_containers() {
    let key = marker();
    for api in GOOGLE {
        for candidates in [
            json!({"content":{"parts":{"text":key}}}),
            json!([{"content":{"parts":{"text":key}}}]),
            json!([{"content":[{"parts":[{"thoughtSignature":key}]}]}]),
            json!([{"content":{"parts":[[{"text":key}]]}}]),
            json!([{"content":{"parts":[{"functionCall":[{"args":{"x":key}}]}]}}]),
        ] {
            let body = format!("data: {}\n\n", json!({"candidates":candidates}));
            let (_, observed) = exchange(api, &key, Reply::sse(&body), &[&key]).await;
            assert_eq!(observed.events.len(), 1);
        }
        let part = json!({"text":key,"thoughtSignature":key,"functionCall":{"args":{"x":key}}});
        let body = format!(
            "data: {}\n\n",
            json!({"candidates":[{"content":{"parts":[part]}}]})
        );
        let (_, observed) = exchange(api, &key, Reply::sse(&body), &[]).await;
        assert_eq!(
            observed.events[0]["candidates"][0]["content"]["parts"][0],
            part
        );
    }
}

fn adjacent_numbers() -> (u128, u128) {
    let seed = uuid::Uuid::new_v4().as_u128();
    (
        100_000_000 + seed % 400_000_000,
        500_000_000 + (seed >> 64) % 400_000_000,
    )
}

#[tokio::test]
async fn publication_rendered_json_token_boundaries() {
    let (a, b) = adjacent_numbers();
    for (key, echo) in [
        (format!("{a},{b}"), json!([a, b])),
        (
            format!(r#"{a}\",\"{b}"#),
            json!([a.to_string(), b.to_string()]),
        ),
    ] {
        let body = format!(
            " {}",
            json!({"error":{"code":400,"status":"overloaded","echo":echo,"detail":42}})
        );
        let sse = format!("data: {body}\n\n");
        for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
            let mut replies = vec![Reply {
                status: "400 Bad Request",
                ..Reply::json(&body)
            }];
            if api != Api::Anthropic {
                replies.push(Reply::sse(&sse));
            }
            for reply in replies {
                let (result, _) = exchange(api, &key, reply, &[&key]).await;
                assert!(
                    is_retryable_assistant_error(&result),
                    "classify the original JSON"
                );
                let error = result.error_message.expect("SDK diagnostic");
                private(&error, &[&key]);
                assert!(error.contains("<redacted>"));
                assert!(!echo[0].is_number() || error.contains(r#""detail":42"#));
            }
        }
    }
}

#[tokio::test]
async fn publication_rendered_metadata_token_boundaries() {
    let (a, b) = adjacent_numbers();
    for key in [format!("{a},{b}"), format!("{a}), Number({b}")] {
        for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
            let body = if api == Api::Anthropic {
                let event = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"input_transformations":[{"type":"clean","path":[a,b]}]});
                format!("event: message_delta\ndata: {event}\n\n")
            } else {
                let event = json!({"promptFeedback":{"echo":[a,b],"detail":42},"candidates":[{"finishReason":"STOP"}]});
                format!("data: {event}\n\n")
            };
            let (result, observed) = exchange(api, &key, Reply::sse(&body), &[&key]).await;
            assert_eq!(observed.events.len(), 1);
            if api == Api::Anthropic {
                let transformation = &observed.events[0]["input_transformations"][0];
                assert_eq!(transformation["type"], "clean");
                assert_eq!(transformation["path"], "<redacted>");
                assert_eq!(
                    json!(result)["diagnostics"][0]["details"]["transformations"][0],
                    *transformation
                );
            } else {
                assert_eq!(observed.events[0]["promptFeedback"]["detail"], 42);
                assert_eq!(observed.events[0]["promptFeedback"]["echo"], "<redacted>");
            }
        }
    }
}

#[tokio::test]
async fn publication_rendered_hook_arrays_respect_generated_content() {
    let (a, b) = adjacent_numbers();
    let key = format!("{a},{b}");
    for api in GOOGLE {
        for malformed in [
            json!([a, b]),
            json!({"candidates":[a,b]}),
            json!({"candidates":[{"content":{"parts":[a,b]}}]}),
        ] {
            let body = format!("data: {malformed}\n\n");
            let (_, observed) = exchange(api, &key, Reply::sse(&body), &[&key]).await;
            assert_eq!(observed.events.len(), 1);
        }
        let part = json!({"text":key,"functionCall":{"name":"draw","args":{"values":[a,b]}}});
        let event = json!({"candidates":[{"content":{"parts":[part]},"finishReason":"STOP"}]});
        let body = format!("data: {event}\n\n");
        let (_, observed) = exchange(api, &key, Reply::sse(&body), &[]).await;
        let unchanged = observed.events[0]["candidates"][0]["content"]["parts"][0] == part;
        assert!(unchanged, "generated text and tool arguments must survive");
    }
}

#[tokio::test]
async fn publication_zero_cookie_preserves_usage() {
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let key = marker();
    for api in GOOGLE.into_iter().chain([Api::Anthropic]) {
        let body = if api == Api::Anthropic {
            let delta = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":42,"output_tokens":7}});
            format!("event: message_delta\ndata: {delta}\n\n")
        } else {
            let chunk = json!({"usageMetadata":{"promptTokenCount":42,"candidatesTokenCount":7,"totalTokenCount":49},"candidates":[{"finishReason":"STOP"}]});
            format!("data: {chunk}\n\n")
        };
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .expect(2)
            .mount(&server)
            .await;
        let mut options = StreamOptions::default();
        options.api_key = Some(key.clone().into());
        let control = private_result(api.start(server.uri(), options.clone()), &[&key]).await;
        assert_eq!(control.usage.total_tokens, 49);
        options.headers = json!({"Cookie":"preference=0"}).as_object().cloned();
        let actual = private_result(api.start(server.uri(), options), &[&key]).await;
        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests[1].headers["cookie"], "preference=0");
        assert_eq!(actual.usage, control.usage);
        assert_eq!(actual.diagnostics, control.diagnostics);
    }
}

#[tokio::test]
async fn publication_usage_rejects_numeric_echoes() {
    let exact = (1u64 << 53) + 1;
    let key = exact.to_string();
    let rounded = (exact - 1).to_string();
    for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
        for number in [exact, exact - 1] {
            let body = if api == Api::Anthropic {
                let start = json!({"type":"message_start","message":{"usage":{"input_tokens":42}}});
                let delta = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":number}});
                format!(
                    "event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
                )
            } else {
                let start = json!({"usageMetadata":{"totalTokenCount":42}});
                let last = json!({"usageMetadata":{"totalTokenCount":number},"candidates":[{"finishReason":"STOP"}]});
                format!("data: {start}\n\ndata: {last}\n\n")
            };
            let (result, _) = exchange(api, &key, Reply::sse(&body), &[&key, &rounded]).await;
            assert_eq!(result.usage.total_tokens, 42);
            assert_eq!(
                result.diagnostics.expect("usage withheld")[0].kind,
                "provider_usage_withheld"
            );
        }
    }
}

#[tokio::test]
async fn publication_usage_checks_derived_totals() {
    let key = ((1u64 << 53) + 1).to_string();
    let rounded = (1u64 << 53).to_string();
    let half = 1u64 << 52;
    for api in std::iter::once(Api::Anthropic).chain(GOOGLE) {
        let body = if api == Api::Anthropic {
            let delta = json!({"type":"message_delta","usage":{"input_tokens":half,"output_tokens":half+1}});
            format!("event: message_delta\ndata: {delta}\n\n")
        } else {
            let chunk =
                json!({"usageMetadata":{"candidatesTokenCount":half,"thoughtsTokenCount":half+1}});
            format!("data: {chunk}\n\n")
        };
        let (result, _) = exchange(api, &key, Reply::sse(&body), &[&key, &rounded]).await;
        assert_eq!(
            result.diagnostics.expect("usage withheld")[0].kind,
            "provider_usage_withheld"
        );
    }
}

#[tokio::test]
async fn publication_google_classifies_without_reason_phrase() {
    let key = marker();
    for api in GOOGLE {
        for (status, retryable) in [("400 overloaded", false), ("429 billing", true)] {
            let reply = Reply {
                status,
                headers: "Content-Type: text/plain\r\n",
                ..Reply::json("denied")
            };
            let (result, _) = exchange(api, &key, reply, &[&key]).await;
            assert_eq!(is_retryable_assistant_error(&result), retryable);
            assert!(result.error_message.expect("error").contains(&status[4..]));
        }
    }
}

#[tokio::test]
async fn publication_google_keeps_synthetic_keys() {
    for api in GOOGLE {
        for key in ["code", "message", "status", "error"] {
            let body = format!("denied {key}");
            let reply = Reply {
                status: "400 Bad Request",
                headers: "Content-Type: text/plain\r\n",
                ..Reply::json(&body)
            };
            let (result, _) = exchange(api, key, reply, &[&body]).await;
            let error: Value =
                ovo_ai::json::from_str(&result.error_message.expect("error")).expect("SDK JSON");
            assert_eq!(
                error,
                json!({"error":{"message":"denied <redacted>","code":400,"status":"Bad Request"}})
            );
        }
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
