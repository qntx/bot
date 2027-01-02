//! `AGENT-PROXY` — host-side injection of the proxy stream function.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::stream::{self, StreamExt as _};
use ovo_agent::{
    Agent, AgentMessage, AgentOptions, AgentTool, AgentToolResult, ToolCallRequest, ToolRun,
    ToolRunEvent,
};
use ovo_ai::agent_proxy::{ProxyStreamOptions, stream_proxy};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{StopReason, TextOrBlocksWithImages};
use ovo_ai::types::message::UserMessage;
use ovo_ai::types::model::Model;
use ovo_ai::types::tool::Tool;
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

async fn serve_proxy(body: String) -> (String, tokio::task::JoinHandle<Vec<u8>>) {
    use tokio::io::AsyncWriteExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind proxy server");
    let address = listener.local_addr().expect("proxy server address");
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept proxy request");
        let request = read_request(&mut socket).await;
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

struct CountingTool {
    declaration: Tool,
    executions: Arc<AtomicUsize>,
}

impl CountingTool {
    fn new() -> Self {
        Self {
            declaration: Tool {
                name: String::from("write"),
                description: String::from("count executions"),
                parameters: serde_json::from_value(json!({"type":"object"})).expect("tool schema"),
                constrained_sampling: None,
            },
            executions: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl AgentTool for CountingTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "counting tool"
    }

    fn execute(&self, _call: ToolCallRequest) -> ToolRun {
        self.executions.fetch_add(1, Ordering::SeqCst);
        stream::once(async { ToolRunEvent::Finished(Ok(AgentToolResult::text("done"))) }).boxed()
    }
}

fn user_text(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text(String::from(text)),
        timestamp: 1,
    })
}

fn injected_proxy_agent(proxy_url: String, tools: Vec<Arc<dyn AgentTool>>) -> Agent {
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
    options.initial_state.tools = tools;
    options.stream_options.base.session_id = Some(String::from("proxy-session"));
    Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn host_injects_proxy_stream_fn() {
    let (proxy_url, server) = serve_proxy(String::from(proxy_body())).await;
    let agent = injected_proxy_agent(proxy_url, Vec::new());

    let request = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        agent
            .prompt(vec![user_text("hello")])
            .expect("prompt")
            .await;
        agent.wait_for_idle().await;
        server.await.expect("proxy server task")
    })
    .await
    .expect("agent becomes idle");

    let head_end = request_head_end(&request).expect("request head");
    let body: Value =
        serde_json::from_slice(request.get(head_end..).expect("request body")).expect("json body");
    assert_eq!(
        body.get("model").and_then(|model| model.get("id")),
        Some(&json!("faux-1"))
    );
    let request_options = body
        .get("options")
        .and_then(Value::as_object)
        .expect("proxy options object");
    assert_eq!(
        request_options.get("sessionId"),
        Some(&json!("proxy-session"))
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

/// parity: AGENT-PROXY
#[tokio::test(flavor = "current_thread")]
async fn agent_proxy_invalid_second_call_never_executes() {
    let prefix = concat!(
        "data: {\"type\":\"start\"}\n",
        "data: {\"type\":\"toolcall_start\",\"contentIndex\":0,\"id\":\"first\",\"toolName\":\"write\"}\n",
        "data: {\"type\":\"toolcall_start\",\"contentIndex\":1,\"id\":\"second\",\"toolName\":\"write\"}\n",
        "data: {\"type\":\"toolcall_end\",\"contentIndex\":0,\"toolCall\":{\"type\":\"toolCall\",\"id\":\"first\",\"name\":\"write\",\"arguments\":{}}}\n"
    );
    let close = r#"data: {"type":"toolcall_end","contentIndex":1,"toolCall":{"type":"toolCall","id":"second","name":"write","arguments":{}}}"#;
    let done = r#"data: {"type":"done","reason":"toolUse","usage":{"input":1,"output":1,"cacheRead":0,"cacheWrite":0,"totalTokens":2,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}"#;
    let numeric_done = r#"data: {"type":"done","reason":0,"usage":{"input":1,"output":1,"cacheRead":0,"cacheWrite":0,"totalTokens":2,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}}}"#;
    for (middle, tail, error) in [
        (String::new(), done, "toolcall_end"),
        (
            format!("{close}\ndata: {{}}"),
            done,
            "Malformed proxy event",
        ),
        (
            format!("{close}\ndata: {{\"type\":1}}"),
            done,
            "Malformed proxy event",
        ),
        (
            close.replace(r#""type":"toolCall","#, ""),
            done,
            "Malformed proxy event",
        ),
        (
            close.replace(r#""type":"toolCall""#, r#""type":"wrong""#),
            done,
            "Malformed proxy event",
        ),
        (
            close.replace(r#""type":"toolCall""#, r#""type":2"#),
            done,
            "Malformed proxy event",
        ),
        (
            String::from(
                r#"data: {"type":"toolcall_end","contentIndex":1,"toolCall":["toolCall","second","write",{}]}"#,
            ),
            done,
            "Malformed proxy event",
        ),
        (String::from(close), numeric_done, "Malformed proxy event"),
    ] {
        let (proxy_url, server) = serve_proxy(format!("{prefix}{middle}\n{tail}")).await;
        let counting = Arc::new(CountingTool::new());
        let executions = Arc::clone(&counting.executions);
        let agent = injected_proxy_agent(proxy_url, vec![counting]);
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            agent
                .prompt(vec![user_text("hello")])
                .expect("prompt")
                .await;
            agent.wait_for_idle().await;
            server.await.expect("proxy server task");
        })
        .await
        .expect("agent becomes idle");
        assert_eq!(
            executions.load(Ordering::SeqCst),
            0,
            "no tool executes on a malformed or unfinished response"
        );
        let state = agent.state();
        assert!(
            matches!(
                state.messages.last(),
                Some(AgentMessage::Assistant(reply)) if reply.stop_reason == StopReason::Error
                    && reply.error_message.as_deref().is_some_and(|message| message.contains(error))
            ),
            "expected one assistant error containing {error}"
        );
    }
}
