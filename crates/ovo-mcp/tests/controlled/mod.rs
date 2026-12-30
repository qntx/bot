//! Controllable peer for deterministic dispatch barriers and virtual time.

use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt as _;
use futures::future::BoxFuture;
use ovo_config::mcp::McpServer;
use ovo_mcp::{ConnectionState, McpConnection, McpError};
use ovo_tools::{ExecError, ExecEvent, ExecRequest, ExecRun, Executor, StdioRun};
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio::time::{Duration, advance};

use super::{Fixture, token};

struct Backend(mpsc::Sender<Peer>);

struct Peer {
    input: mpsc::Receiver<Bytes>,
    output: mpsc::Sender<ExecEvent>,
    shutdown: oneshot::Sender<ExecError>,
}

impl Executor for Backend {
    fn exec(&self, _: ExecRequest) -> ExecRun {
        Box::pin(futures::stream::empty())
    }

    fn open_stdio(&self, request: ExecRequest) -> BoxFuture<'static, Result<StdioRun, ExecError>> {
        let sessions = self.0.clone();
        Box::pin(async move {
            let (stdin, input) = mpsc::channel(1);
            let (output, events) = mpsc::channel(32);
            let (shutdown, mut failure) = oneshot::channel();
            sessions
                .send(Peer {
                    input,
                    output,
                    shutdown,
                })
                .await
                .map_err(|_| ExecError::Aborted)?;
            let stream = futures::stream::unfold(events, |mut events| async move {
                events.recv().await.map(|item| (item, events))
            })
            .take_until(request.signal.cancelled_owned())
            .chain(futures::stream::once(async move {
                ExecEvent::Exit(Err(failure.try_recv().unwrap_or(ExecError::Aborted)))
            }));
            Ok(StdioRun {
                stdin,
                output: Box::pin(stream),
            })
        })
    }
}

impl Peer {
    async fn receive(&mut self) -> Value {
        serde_json::from_slice(&self.input.recv().await.expect("request")).expect("json")
    }

    async fn send(&self, value: Value) {
        let line = format!("{value}\n");
        self.output
            .send(ExecEvent::Output(line.into()))
            .await
            .expect("live generation");
    }

    async fn initialize(&mut self) {
        let request = self.receive().await;
        self.send(json!({"jsonrpc":"2.0","id":request.get("id"),"result":{
            "protocolVersion":"2025-11-25","capabilities":{},"serverInfo":{"name":"peer","version":"1"}
        }})).await;
        assert_eq!(
            self.receive().await.get("method"),
            Some(&json!("notifications/initialized")),
            "finish handshake"
        );
    }

    async fn progress(&mut self, id: u64) {
        self.send(json!({"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":id,"progress":1}})).await;
        // A ping response proves the earlier progress was consumed before advancing time.
        self.send(json!({"jsonrpc":"2.0","id":"barrier","method":"ping"}))
            .await;
        assert_eq!(
            self.receive().await.get("id"),
            Some(&json!("barrier")),
            "progress barrier"
        );
    }
}

fn connection() -> (Arc<McpConnection>, mpsc::Receiver<Peer>) {
    let (tx, rx) = mpsc::channel(1);
    let mut fixture = Fixture::new("peer");
    Arc::get_mut(&mut fixture.host).expect("exclusive").executor = Arc::new(Backend(tx));
    let client =
        McpConnection::new(fixture.host, McpServer::stdio("peer", "local")).expect("client");
    (Arc::new(client), rx)
}

async fn open(client: &McpConnection, sessions: &mut mpsc::Receiver<Peer>) -> Peer {
    let (result, peer) = tokio::join!(client.connect(token()), async {
        let mut peer = sessions.recv().await.expect("opening");
        assert_eq!(
            client.state(),
            ConnectionState::Connecting,
            "awaiting handshake"
        );
        peer.initialize().await;
        peer
    });
    result.expect("connected");
    peer
}

async fn connected() -> (Arc<McpConnection>, Peer) {
    let (client, mut sessions) = connection();
    let peer = open(&client, &mut sessions).await;
    (client, peer)
}

#[tokio::test(start_paused = true)]
async fn process_lifecycle_cleanup_failure() {
    for during_close in [true, false] {
        let (client, mut sessions) = connection();
        let mut peer = open(&client, &mut sessions).await;
        let call = client.call_tool("effect", Map::new(), token());
        tokio::pin!(call);
        assert!(futures::poll!(&mut call).is_pending());
        peer.receive().await;
        let failure = ExecError::Backend("wait failed".into());
        if during_close {
            peer.shutdown.send(failure).expect("inject wait failure");
        } else {
            peer.output
                .send(ExecEvent::Exit(Err(failure)))
                .await
                .expect("exit");
            peer.output.closed().await;
            assert_eq!(client.connect(token()).await, Err(McpError::Transport));
            assert!(
                sessions.try_recv().is_err(),
                "no replacement after failed cleanup"
            );
        }
        let (first, second) = tokio::join!(client.close(), client.close());
        for result in [first, second, client.close().await] {
            assert_eq!(result, Err(McpError::Transport), "shared cleanup failure");
        }
        assert_eq!(
            call.await.expect_err("unacknowledged"),
            McpError::OutcomeUnknown { request_id: 2 }
        );
    }
}

#[tokio::test]
async fn process_lifecycle_executor_timeout() {
    let (client, mut peer) = connected().await;
    let call = client.call_tool("effect", Map::new(), token());
    tokio::pin!(call);
    assert!(futures::poll!(&mut call).is_pending());
    peer.receive().await;
    peer.output
        .send(ExecEvent::Exit(Err(ExecError::TimedOut {
            timeout: Duration::from_secs(1),
            shell_exit: None,
        })))
        .await
        .expect("executor deadline");
    assert_eq!(
        call.await.expect_err("lost dispatch"),
        McpError::OutcomeUnknown { request_id: 2 }
    );
    client.close().await.expect("executor finished cleanup");
}

#[tokio::test]
async fn process_lifecycle_handshake_shape() {
    let info = json!({"name":"check","version":"1"});
    for result in [
        json!(["2025-11-25", {}, info, null, null]),
        json!({"protocolVersion":"2025-11-25","capabilities":[],"serverInfo":info}),
        json!({"protocolVersion":"2025-11-25","capabilities":{},"serverInfo":["name",null,"1",null,null,null]}),
    ] {
        let (client, mut sessions) = connection();
        let opening = client.connect(token());
        tokio::pin!(opening);
        assert!(futures::poll!(&mut opening).is_pending());
        let mut peer = sessions.recv().await.expect("opening");
        let request = peer.receive().await;
        peer.send(json!({"jsonrpc":"2.0","id":request.get("id"),"result":result}))
            .await;
        assert_eq!(
            opening.await,
            Err(McpError::Protocol),
            "invalid handshake: {result}"
        );
        client.close().await.expect("reap");
    }
}

#[tokio::test]
async fn process_lifecycle_list_shape() {
    for result in [
        json!([null, null, null, null, null, []]),
        json!({"tools":[],"nextCursor":null}),
        json!({"tools":[["name",null,null,{"type":"object"},null,null,null,null]]}),
    ] {
        let (client, mut peer) = connected().await;
        let list = client.list_tools(token());
        tokio::pin!(list);
        assert!(futures::poll!(&mut list).is_pending());
        let request = peer.receive().await;
        peer.send(json!({"jsonrpc":"2.0","id":request.get("id"),"result":result}))
            .await;
        assert_eq!(list.await.expect_err("invalid page"), McpError::Protocol);
        client.close().await.expect("reap");
    }
}

#[tokio::test]
async fn process_lifecycle_tool_shape() {
    for (field, result) in [
        ("result", json!({"content":null,"isError":false})),
        ("result", json!([null, [], null, false, null])),
        ("result", json!({"isError":true})),
        ("result", json!({"content":[],"isError":null})),
        ("result", json!({"content":[],"structuredContent":[]})),
        ("result", json!({"content":[],"_meta":null})),
        ("error", json!([-32602, "rejected", null])),
    ] {
        let (client, mut peer) = connected().await;
        let call = client.call_tool("effect", Map::new(), token());
        tokio::pin!(call);
        assert!(futures::poll!(&mut call).is_pending());
        let request = peer.receive().await;
        peer.send(json!({"jsonrpc":"2.0","id":request.get("id"),(field):result}))
            .await;
        assert_eq!(
            call.await.expect_err("invalid acknowledgement"),
            McpError::OutcomeUnknown { request_id: 2 }
        );
        assert_eq!(client.state(), ConnectionState::Disconnected);
        client.close().await.expect("reap");
    }
}

pub(super) async fn interleavings() {
    tokio::time::pause();
    for matching in [false, true] {
        progress_deadline(matching).await;
    }
    absolute_cap().await;
    capacity().await;
    cancellations().await;
    opening_cancellation().await;
    full_writer().await;
    interrupted_sibling().await;
    broken_writer().await;
    outbound_limit().await;
    shared_opening().await;
    restart_orders().await;
    tokio::time::resume();
}

#[derive(Clone, Copy)]
enum Interruption {
    Cancel,
    InvalidEnvelope,
    WrongResult,
    Timeout,
}

async fn restart_orders() {
    let actions = [
        Interruption::Cancel,
        Interruption::InvalidEnvelope,
        Interruption::WrongResult,
        Interruption::Timeout,
    ];
    for first in actions {
        for second in actions {
            let (client, mut sessions) = connection();
            for action in [first, second] {
                let mut peer = open(&client, &mut sessions).await;
                retire(&client, &mut peer, action).await;
                assert!(peer.input.recv().await.is_none(), "retired writer");
                assert!(
                    peer.output
                        .try_send(ExecEvent::Output("late reply\n".into()))
                        .is_err(),
                    "retired reader"
                );
            }
            client.close().await.expect("close");
            client.close().await.expect("repeat");
        }
    }
}

async fn progress_deadline(matching: bool) {
    let (client, mut peer) = connected().await;
    let operation = Arc::clone(&client);
    let task = tokio::spawn(async move { operation.list_tools(token()).await });
    let request = peer.receive().await;
    assert_eq!(
        request.pointer("/params/_meta/progressToken"),
        Some(&json!(2)),
        "live token"
    );
    advance(Duration::from_secs(59)).await;
    peer.progress(if matching { 2 } else { 1 }).await;
    advance(Duration::from_secs(2)).await;
    tokio::task::yield_now().await;
    if matching {
        assert!(
            !task.is_finished(),
            "matching progress extends idle timeout"
        );
        peer.send(json!({"jsonrpc":"2.0","id":2,"result":{"tools":[]}}))
            .await;
        assert_eq!(
            task.await.expect("task").expect("extended").len(),
            0,
            "empty list"
        );
    } else {
        assert!(
            task.is_finished(),
            "stale progress cannot extend the timeout"
        );
        assert_eq!(
            task.await.expect("task").expect_err("idle timeout"),
            McpError::Timeout,
            "idle deadline"
        );
        assert_eq!(
            client.state(),
            ConnectionState::Disconnected,
            "retire on timeout"
        );
    }
    client.close().await.expect("close");
}

async fn absolute_cap() {
    let (client, mut peer) = connected().await;
    let operation = Arc::clone(&client);
    let task = tokio::spawn(async move { operation.list_tools(token()).await });
    peer.receive().await;
    advance(Duration::from_secs(58)).await;
    peer.send(json!({"jsonrpc":"2.0","id":2,"result":{"tools":[],"nextCursor":"next"}}))
        .await;
    assert_eq!(
        peer.receive().await.get("id"),
        Some(&json!(3)),
        "second page"
    );
    for _ in 0..9 {
        advance(Duration::from_secs(59)).await;
        peer.progress(3).await;
    }
    advance(Duration::from_secs(12)).await;
    tokio::task::yield_now().await;
    assert!(task.is_finished(), "cap includes the first page");
    assert_eq!(
        task.await.expect("task").expect_err("absolute timeout"),
        McpError::Timeout,
        "absolute deadline"
    );
    client.close().await.expect("close");
}

async fn capacity() {
    let (client, mut peer) = connected().await;
    let mut tasks = Vec::new();
    for _ in 0..32 {
        let operation = Arc::clone(&client);
        tasks.push(tokio::spawn(
            async move { operation.list_tools(token()).await },
        ));
        peer.receive().await;
    }
    assert_eq!(
        client.list_tools(token()).await.expect_err("33rd"),
        McpError::Busy,
        "32 slots"
    );
    client.close().await.expect("close");
    for task in tasks {
        assert_eq!(
            task.await.expect("task").expect_err("pending"),
            McpError::Closed,
            "terminate every ID"
        );
    }
    assert!(peer.input.recv().await.is_none(), "writer closed");
}

async fn cancellations() {
    for action in 0..4 {
        let (client, mut peer) = connected().await;
        let signal = token();
        let operation = Arc::clone(&client);
        let cancel = signal.clone();
        let task =
            tokio::spawn(async move { operation.call_tool("effect", Map::new(), cancel).await });
        assert_eq!(
            peer.receive().await.get("id"),
            Some(&json!(2)),
            "tool dispatch"
        );
        match action {
            0 => signal.cancel(),
            1 => client.close().await.expect("close"),
            2 => drop(peer.output),
            _ => advance(Duration::from_secs(61)).await,
        }
        assert_eq!(
            task.await.expect("task").expect_err("unacknowledged"),
            McpError::OutcomeUnknown { request_id: 2 },
            "after dispatch {action}"
        );
        client.close().await.expect("reap");
        assert!(peer.input.recv().await.is_none(), "no replay");
    }
}

async fn opening_cancellation() {
    let (client, mut sessions) = connection();
    let start = tokio::time::Instant::now();
    let mut peer = {
        let cancel = token();
        let opening = client.connect(cancel.clone());
        tokio::pin!(opening);
        assert!(futures::poll!(&mut opening).is_pending(), "opening");
        let mut peer = sessions.recv().await.expect("opening");
        peer.receive().await;
        cancel.cancel();
        assert_eq!(
            opening.await,
            Err(McpError::Cancelled),
            "cancel the last opener"
        );
        peer
    };
    assert!(
        peer.input.recv().await.is_none(),
        "unclaimed opening stopped"
    );
    assert!(
        start.elapsed().is_zero(),
        "did not wait for an idle timeout"
    );
    let mut next = open(&client, &mut sessions).await;
    assert!(
        peer.output.is_closed(),
        "no previous reader survives restart"
    );
    drop(client);
    assert!(
        next.input.recv().await.is_none(),
        "drop stops the current generation"
    );
}

async fn retire(client: &McpConnection, peer: &mut Peer, action: Interruption) {
    let cancel = token();
    let call = client.call_tool("effect", Map::new(), cancel.clone());
    tokio::pin!(call);
    assert!(futures::poll!(&mut call).is_pending(), "await reply");
    assert_eq!(
        peer.receive().await.get("id"),
        Some(&json!(2)),
        "generation-local ID"
    );
    match action {
        Interruption::Cancel => cancel.cancel(),
        Interruption::InvalidEnvelope => peer.send(json!({"invalid":true})).await,
        Interruption::WrongResult => {
            peer.send(json!({"jsonrpc":"2.0","id":2,"result":{"tools":[]}}))
                .await;
        }
        Interruption::Timeout => advance(Duration::from_secs(61)).await,
    }
    assert_eq!(
        call.await.expect_err("unacknowledged"),
        McpError::OutcomeUnknown { request_id: 2 },
        "dispatch cannot be repeated"
    );
    assert_eq!(
        client.state(),
        ConnectionState::Disconnected,
        "no implicit reconnect"
    );
}

async fn shared_opening() {
    let (client, mut sessions) = connection();
    let cancel = token();
    let first = client.connect(cancel.clone());
    let second = client.connect(token());
    tokio::pin!(first, second);
    assert!(futures::poll!(&mut first).is_pending(), "start opening");
    assert!(futures::poll!(&mut second).is_pending(), "join opening");
    let mut peer = sessions.recv().await.expect("opening");
    cancel.cancel();
    assert_eq!(first.await, Err(McpError::Cancelled), "independent opener");
    peer.initialize().await;
    second.await.expect("remaining opener");
    client.close().await.expect("close");
    assert!(sessions.try_recv().is_err(), "one opening");
}

async fn outbound_limit() {
    let (client, mut peer) = connected().await;
    let mut payload = 0;
    for id in [2, 3] {
        let args = Map::from_iter([("text".into(), json!("x".repeat(payload)))]);
        let call = client.call_tool("send", args, token());
        tokio::pin!(call);
        assert!(futures::poll!(&mut call).is_pending(), "frame within limit");
        let bytes = peer.input.recv().await.expect("frame");
        if id == 2 {
            payload = 16 * 1024 * 1024 + 1 - bytes.len();
        } else {
            assert_eq!(bytes.len(), 16 * 1024 * 1024 + 1, "payload plus newline");
        }
        peer.send(json!({"jsonrpc":"2.0","id":id.to_string(),"result":{"content":[]}}))
            .await;
        call.await.expect("numeric string ID");
    }
    let args = Map::from_iter([("text".into(), json!("x".repeat(payload + 1)))]);
    assert_eq!(
        client
            .call_tool("send", args, token())
            .await
            .expect_err("outbound"),
        McpError::Protocol,
        "one byte over"
    );
    assert!(peer.input.try_recv().is_err(), "oversized frame not queued");
    client.close().await.expect("close");
}

async fn broken_writer() {
    let (client, mut sessions) = connection();
    let mut peer = open(&client, &mut sessions).await;
    peer.input.close();
    let result = client.call_tool("effect", Map::new(), token()).await;
    assert_eq!(
        result.expect_err("no writer"),
        McpError::Transport,
        "failed before dispatch"
    );
    assert_eq!(
        client.state(),
        ConnectionState::Disconnected,
        "unusable writer retired"
    );
    let _replacement = open(&client, &mut sessions).await;
    client.close().await.expect("cleanup");
}

async fn interrupted_sibling() {
    let (client, mut sessions) = connection();
    let mut peer = open(&client, &mut sessions).await;
    let list = client.list_tools(token());
    tokio::pin!(list);
    assert!(futures::poll!(&mut list).is_pending(), "pending list");
    peer.receive().await;
    {
        let call = client.call_tool("effect", Map::new(), token());
        tokio::pin!(call);
        assert!(futures::poll!(&mut call).is_pending(), "concurrent effect");
        peer.receive().await;
    }
    assert_eq!(
        list.await.expect_err("interrupted generation"),
        McpError::Transport,
        "only terminal shutdown is Closed"
    );
    let _replacement = open(&client, &mut sessions).await;
    client.close().await.expect("cleanup");
}

async fn full_writer() {
    let (client, mut peer) = connected().await;
    let queued = client.list_tools(token());
    tokio::pin!(queued);
    assert!(futures::poll!(&mut queued).is_pending(), "fill writer");
    let cancel = token();
    let waiting = client.call_tool("effect", Map::new(), cancel.clone());
    tokio::pin!(waiting);
    assert!(
        futures::poll!(&mut waiting).is_pending(),
        "blocked on permit"
    );
    cancel.cancel();
    assert_eq!(
        waiting.await.expect_err("cancel"),
        McpError::Cancelled,
        "not yet dispatched"
    );
    client.close().await.expect("close full writer");
    assert_eq!(
        queued.await.expect_err("closed"),
        McpError::Closed,
        "terminate queued read"
    );
    assert_eq!(
        peer.receive().await.get("method"),
        Some(&json!("tools/list")),
        "only original frame"
    );
    assert!(
        peer.input.recv().await.is_none(),
        "cancelled dispatch absent"
    );
}
