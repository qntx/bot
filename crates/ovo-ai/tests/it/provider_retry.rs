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
    fn key_header(self) -> &'static str {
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
        let mut model: Model = serde_json::from_value(fixture["model"].clone()).expect("model");
        let context: Context = serde_json::from_value(fixture["context"].clone()).expect("context");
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
    pub body: &'a str,
}

impl<'a> Reply<'a> {
    pub(super) fn sse(body: &'a str) -> Self {
        Self {
            end: End::Close,
            status: "200 OK",
            headers: "Content-Type: text/event-stream\r\n",
            body,
        }
    }

    pub(super) fn json(body: &'a str) -> Self {
        Self {
            end: End::Close,
            status: "429 Busy",
            headers: "Content-Type: application/json\r\n",
            body,
        }
    }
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
        private(
            &ovo_ai::json::to_string(&transcript).expect("transcript"),
            forbidden,
        );
    };
    let mut terminals = 0;
    check(stream.partial());
    while let Some(event) = stream.next().await {
        private(&format!("{event:?}"), forbidden);
        private(&ovo_ai::json::to_string(&event).expect("event"), forbidden);
        check(stream.partial());
        if matches!(
            event,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        ) {
            terminals += 1;
        }
    }
    assert_eq!(terminals, 1);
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
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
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
    let callbacks = observations.clone();
    options.on_response = Some(Arc::new(move |metadata, _| {
        callbacks
            .lock()
            .expect("callbacks")
            .responses
            .push(metadata.clone());
        Box::pin(async {})
    }));
    let hooks = observations.clone();
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        hooks.lock().expect("hooks").events.push(event.clone());
        Box::pin(async {})
    }));
    let server = async {
        let (mut socket, _) = listener.accept().await.expect("request");
        let mut request = Vec::new();
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            assert!(socket.read_buf(&mut request).await.expect("headers") > 0);
        }
        let end = request
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("headers")
            + 4;
        let headers = std::str::from_utf8(&request[..end]).expect("utf8");
        assert!(
            headers
                .lines()
                .any(|line| line == format!("{}: {key}", api.key_header()))
        );
        assert!(
            headers
                .lines()
                .any(|line| line == format!("authorization: Bearer {}", bearer(key)))
        );
        let length: usize = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .expect("length")
            .parse()
            .expect("size");
        while request.len() < end + length {
            assert!(socket.read_buf(&mut request).await.expect("request body") > 0);
        }
        let response = format!(
            "HTTP/1.1 {}\r\nConnection: close\r\n{}\r\n{}",
            reply.status, reply.headers, reply.body
        );
        socket
            .write_all(response.as_bytes())
            .await
            .expect("response");
        match reply.end {
            End::Close => socket.shutdown().await.expect("eof"),
            End::Hold => (),
            End::Cancel => signal.cancel(),
        }
        socket
    };
    let stream = api.start(url, options);
    let (_socket, result) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(server, private_result(stream, forbidden))
    })
    .await
    .expect("one request and terminal");
    let observed = std::mem::take(&mut *observations.lock().expect("observations"));
    for response in &observed.responses {
        private(&format!("{response:?}"), forbidden);
        private(
            &ovo_ai::json::to_string(&response.headers).expect("headers"),
            forbidden,
        );
    }
    private(&format!("{:?}", observed.events), forbidden);
    private(
        &ovo_ai::json::to_string(&observed.events).expect("hooks"),
        forbidden,
    );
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
    assert!(is_retryable_assistant_error(&result));
    assert!(
        result
            .error_message
            .expect("SDK error")
            .contains("overloaded <redacted> <redacted>")
    );
    assert_eq!(observed.responses.len(), 1);
    if api == Api::Anthropic {
        assert_eq!(
            observed.responses[0].headers["content-type"],
            "application/json; echo=<redacted>"
        );
    } else {
        assert!(observed.responses[0].headers.is_empty());
        let (_, observed) = exchange(
            api,
            &key,
            Reply {
                headers: &headers,
                ..Reply::json("not JSON")
            },
            &[&key, &token],
        )
        .await;
        assert_eq!(observed.responses[0].headers["x-trace"], "<redacted>");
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
            assert!(is_retryable_assistant_error(&result));
        }
        assert!(
            result
                .error_message
                .expect("SSE error")
                .contains("<redacted>")
        );
    }
}

pub(super) async fn stream_metadata(api: Api) {
    let key = marker();
    let token = bearer(&key);
    let stop = format!("unknown-{key}");
    let body = if api == Api::Anthropic {
        let start = json!({"type":"message_start","message":{"id":key,"model":token,"extra":{(key.as_str()):token,"clean":42}}});
        let delta = json!({"type":"message_delta","delta":{"stop_reason":stop}});
        format!("event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {delta}\n\n")
    } else {
        let first = json!({"responseId":key,"modelVersion":token,"promptFeedback":{"clean":42,(key.as_str()):token,"sdkHttpResponse":{"headers":{(key.to_ascii_lowercase()):key}}}});
        let last = json!({"candidates":[{"finishReason":stop}]});
        format!("data: {first}\n\ndata: {last}\n\n")
    };
    let lower = key.to_ascii_lowercase();
    let (result, observed) = exchange(api, &key, Reply::sse(&body), &[&key, &token, &lower]).await;
    assert_eq!(result.response_id.as_deref(), Some("<redacted>"));
    assert_eq!(
        result.raw_stop_reason.as_deref(),
        Some("unknown-<redacted>")
    );
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unhandled stop reason: unknown-<redacted>")
    );
    assert_eq!(observed.events.len(), 2);
    let first = &observed.events[0];
    if api == Api::Anthropic {
        assert_eq!(result.response_model.as_deref(), Some("<redacted>"));
        assert_eq!(first["message"]["extra"]["clean"], 42);
    } else {
        assert_eq!(first["modelVersion"], "<redacted>");
        assert_eq!(first["promptFeedback"]["clean"], 42);
    }
    let body = if api == Api::Anthropic {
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
    let (result, observed) = exchange(api, &key, Reply::sse(&body), &[]).await;
    assert_eq!(json!(result)["content"][0]["text"], key);
    assert!(observed.events[0].to_string().contains(&key));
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
    let text = message.error_message.expect("complete error");
    if api == Api::Anthropic {
        assert_eq!(text, format!("429 {clean}"));
    } else {
        let parsed: Value = ovo_ai::json::from_str(&text).expect("synthetic status");
        assert_eq!(parsed["error"]["message"], clean);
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
                .expect("overflow")
                .contains("response body exceeded 65536 bytes")
        );
        assert_eq!(
            observed.responses[0].headers.get("x-transport"),
            Some(&json!("<redacted>"))
        );
    }
}

pub(super) async fn cuts(api: Api, disconnected: bool) {
    let prefix = marker();
    let key = format!("{prefix}% +\"\\z");
    let form = url::form_urlencoded::byte_serialize(key.as_bytes()).collect::<String>();
    let escaped = ovo_ai::json::to_string(&key).expect("json");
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
                    headers,
                    end,
                    ..Reply::json(&body)
                };
                let (result, _) = exchange(api, key, reply, &[prefix, "pppppp"]).await;
                let error = result.error_message.expect("error");
                match end {
                    End::Cancel => assert_eq!(
                        result.stop_reason,
                        ovo_ai::types::content::StopReason::Aborted
                    ),
                    End::Hold => assert!(error.contains("<truncated>")),
                    End::Close if disconnected => assert!(error.contains("HTTP request failed")),
                    End::Close => assert!(error.contains("response body exceeded 65536 bytes")),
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
    assert!(observed.keys().all(|name| !name.contains(&lower)));
    assert_eq!(observed["x-control"], lower, "values are case sensitive");
}

pub(super) async fn fetch_bytes(api: Api) {
    let key = format!("{}é", marker());
    let projected = format!("{}Ã©", key.trim_end_matches('é'));
    let echo = format!("X-Echo: before {key}\r\nX-Control: café\r\n");
    let observed = header_projection(api, &key, &echo, &[&key, &projected]).await;
    assert_eq!(observed["x-echo"], "before <redacted>");
    assert_eq!(observed["x-control"], "cafÃ©");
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
    let (_, mut observed) = exchange(api, key, error, forbidden).await;
    assert_eq!(observed.responses.len(), 1);
    let response = observed.responses.pop().expect("error response");
    assert_eq!(response.status, 429);
    if api != Api::Anthropic {
        assert!(response.headers.is_empty());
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
    assert_eq!(observed.responses.len(), 1);
    let headers = &observed.responses[0].headers;
    assert_eq!(headers["x-repeat"], "first, second");
    assert_eq!(headers["set-cookie"], "b=2");
    if api == Api::Anthropic {
        assert_eq!(response.headers, *headers);
    } else {
        assert_eq!(observed.events.len(), 2);
        for event in observed.events {
            assert_eq!(
                event["sdkHttpResponse"]["headers"].as_object(),
                Some(headers)
            );
        }
    }
    headers.clone()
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
