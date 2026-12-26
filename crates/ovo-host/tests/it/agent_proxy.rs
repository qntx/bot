//! `AGENT-PROXY` — host-side injection of the proxy stream function.

use std::sync::Arc;

use ovo_agent::{Agent, AgentMessage, AgentOptions};
use ovo_ai::agent_proxy::{ProxyStreamOptions, stream_proxy};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{StopReason, TextOrBlocksWithImages};
use ovo_ai::types::message::UserMessage;
use ovo_ai::types::model::Model;
use serde_json::{Value, json};

fn model() -> Model {
    serde_json::from_value(json!({
        "id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"https://provider.invalid",
        "input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
        "reasoning":false,"contextWindow":128_000,"maxTokens":16384
    }))
    .expect("model deserializes")
}

fn request_head_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| index + 4)
}

fn request_content_length(head: &[u8]) -> usize {
    String::from_utf8_lossy(head)
        .split("\r\n")
        .skip(1)
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap_or(0))
        })
        .unwrap_or(0)
}

async fn read_request(socket: &mut tokio::net::TcpStream) -> Vec<u8> {
    use tokio::io::AsyncReadExt as _;

    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = socket.read(&mut chunk).await.expect("read proxy request");
        assert!(read > 0, "client closed before completing its request");
        bytes.extend_from_slice(chunk.get(..read).expect("read length within chunk"));
        let complete = request_head_end(&bytes).is_some_and(|end| {
            bytes.len()
                >= end + request_content_length(bytes.get(..end).expect("request head in buffer"))
        });
        if complete {
            return bytes;
        }
        assert!(
            bytes.len() <= 65_536,
            "test proxy request grew beyond its bound"
        );
    }
}

const fn proxy_body() -> &'static str {
    concat!(
        "data: {\"type\":\"start\"}\n",
        "data: {\"type\":\"text_start\",\"contentIndex\":0}\n",
        "data: {\"type\":\"text_delta\",\"contentIndex\":0,\"delta\":\"proxied\"}\n",
        "data: {\"type\":\"text_end\",\"contentIndex\":0}\n",
        "data: {\"type\":\"done\",\"reason\":\"stop\",\"usage\":{\"input\":1,\"output\":1,\"cacheRead\":0,\"cacheWrite\":0,\"totalTokens\":2,\"cost\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0,\"total\":0}}}"
    )
}

async fn serve_proxy() -> (String, tokio::task::JoinHandle<Vec<u8>>) {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind proxy server");
    let address = listener.local_addr().expect("proxy server address");
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept proxy request");
        let request = read_request(&mut socket).await;
        let body = proxy_body();
        socket
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .as_bytes(),
            )
            .await
            .expect("write proxy response");
        request
    });
    (format!("http://{address}"), task)
}

fn user_text(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 1,
    })
}

#[tokio::test(flavor = "current_thread")]
async fn agent_options_inject_stream_fn_through_proxy() {
    let (proxy_url, server) = serve_proxy().await;
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let stream_fn = Arc::new(
        move |model: &Model, context: TranscriptContext, options: SimpleStreamOptions| {
            stream_proxy(
                Arc::clone(&http),
                model.clone(),
                context,
                ProxyStreamOptions {
                    proxy_url: proxy_url.parse().expect("proxy url parses"),
                    auth_token: secrecy::SecretString::from(String::from("synthetic-proxy-token")),
                    options,
                },
            )
            .map_err(|error| ovo_agent::RunFailure(error.to_string()))
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    options.stream_options.base.session_id = Some(String::from("proxy-session"));
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );

    let handle = agent.prompt(vec![user_text("hello")]).expect("prompt");
    handle.await;
    agent.wait_for_idle().await;

    let request = server.await.expect("proxy server task");
    let request = String::from_utf8(request).expect("proxy request utf8");
    let (head, body) = request
        .split_once("\r\n\r\n")
        .expect("proxy request head terminator");
    assert!(
        head.starts_with("POST /api/stream HTTP/1.1\r\n"),
        "the injected stream posts to the proxy endpoint: {head}"
    );
    assert!(
        head.contains("authorization: Bearer synthetic-proxy-token"),
        "the injected stream sends bearer auth: {head}"
    );
    assert!(
        head.contains("content-type: application/json"),
        "the injected stream sends JSON: {head}"
    );
    let body: Value = ovo_ai::json::from_str(body).expect("proxy request json");
    let model_id = body
        .get("model")
        .and_then(|model| model.get("id"))
        .expect("proxy model id");
    assert_eq!(
        model_id,
        &json!("faux-1"),
        "the agent model reaches the proxy"
    );
    let request_options = body
        .get("options")
        .and_then(Value::as_object)
        .expect("proxy options object");
    assert_eq!(
        request_options.get("sessionId"),
        Some(&json!("proxy-session")),
        "agent stream options reach the proxy"
    );
    let option_keys = request_options
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        option_keys,
        ["sessionId"],
        "only serializable stream option data leaves the host"
    );

    let state = agent.state();
    let assistant = state
        .messages
        .iter()
        .find_map(|message| match message {
            AgentMessage::Assistant(message) => Some(message),
            _ => None,
        })
        .expect("assistant reply");
    assert_eq!(assistant.stop_reason, StopReason::Stop);
    assert_eq!(
        json!(assistant.content),
        json!([{"type":"text","text":"proxied"}]),
        "the agent consumes the reconstructed proxy stream"
    );
}
