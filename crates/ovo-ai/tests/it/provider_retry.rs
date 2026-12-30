//! Observe the public stream and both callbacks across the same loopback exchanges.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
use ovo_ai::api::google_vertex::GoogleVertexApi;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::file_read::NoFileRead;
use ovo_ai::http::client::HttpClient;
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

pub(super) struct Reply<'a> {
    pub status: &'a str,
    pub headers: &'a str,
    pub body: &'a str,
}

impl<'a> Reply<'a> {
    pub(super) fn sse(body: &'a str) -> Self {
        Self {
            status: "200 OK",
            headers: "Content-Type: text/event-stream\r\n",
            body,
        }
    }

    pub(super) fn json(body: &'a str) -> Self {
        Self {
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

async fn private_result(mut stream: AssistantStream, forbidden: &[&str]) -> AssistantMessage {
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
            ("authorization".into(), json!(format!("Bearer token-{key}"))),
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
        socket.shutdown().await.expect("eof");
    };
    let stream = api.start(url, options);
    let ((), result) = tokio::time::timeout(Duration::from_secs(5), async {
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

pub(super) fn marker() -> String {
    format!("MiXeD{}", uuid::Uuid::new_v4().simple())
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
