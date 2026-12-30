//! Offline integration with a real, stateful stdio server.
#![cfg(unix)]
#![expect(
    clippy::tests_outside_test_module,
    reason = "standalone integration test crate"
)]
#![allow(
    clippy::expect_used,
    reason = "fixture failures should fail the integration test at their source"
)]

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::sync::Arc;

use ovo_ai::auth::env::MapEnv;
use ovo_config::AgentDir;
use ovo_config::mcp::{McpProtocol, McpServer, McpTransport};
use ovo_mcp::{ConnectionState, McpConnection, McpError, McpHost};
use ovo_tools::LocalExecutor;
use serde_json::{Map, json};
use tokio_util::sync::CancellationToken;

const SERVER: &str = r"#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

def send(**fields):
    print('', json.dumps(dict(jsonrpc='2.0', **fields)), sep='\n', flush=True)

home = Path.cwd().parent
assert Path(sys.argv[1]).parent == home
assert os.environ['LEFT'] == os.environ['RIGHT'] == 'ok'
assert os.environ['EXTRA'] == 'from-env'
mode = sys.argv[2]
with open('starts', 'a') as f: print(os.getpid(), file=f)
print(sys.argv[3] * 10000, file=sys.stderr, flush=True)
ready = False
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get('method')
    if method == 'initialize':
        initial = msg['id']
        assert msg['params']['protocolVersion'] == '2025-11-25'
        assert 'roots' in msg['params']['capabilities']
        if mode == 'bad': print('?', flush=True); continue
        if mode == 'exit': sys.exit()
        send(id='root', method='roots/list')
    elif msg.get('id') == 'root':
        assert msg['result']['roots'] == [{'name':home.name, 'uri':home.as_uri()}]
        send(id=initial, result=dict(protocolVersion='2025-11-25', capabilities={'tools':{}},serverInfo={'name':'test','version':'1'}))
    elif method == 'notifications/initialized': ready = True
    elif method == 'tools/call':
        assert ready and msg['params']['_meta']['progressToken'] == msg['id']
        name = msg['params']['name']
        if name == 'effect':
            with open('effects', 'a') as f: print(msg['id'], file=f)
            sys.exit()
        if name == 'reject':
            send(id=msg['id'],error={'code':-32602,'message':sys.argv[3]})
            continue
        if name == 'hold':
            import subprocess
            helper = subprocess.Popen(['sleep','30'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True)
            Path('helper').write_text(str(helper.pid))
        assert msg['params']['arguments'] == {'test':42}
        send(id=msg['id'],result={'content':[{'type':'text','text':'ok'}]})
    elif method == 'tools/list':
        assert ready
        if mode == 'stall': continue
        if mode == 'closed-stdin':
            import signal
            os.close(0)
            send(id=msg['id'], result={'tools':[]})
            signal.pause()
        page = msg['params'].get('cursor', 'first')
        result = {'tools':[dict(name=page,inputSchema={'type':'object'})]}
        if page == 'first' or mode == 'repeat': result['nextCursor'] = 'second'
        if mode in ['limit','over']:
            payload = json.dumps(dict(jsonrpc='2.0',id=msg['id'],result=result))
            print(payload.ljust(2**24 + int(mode == 'over')),flush=True)
            continue
        if mode in ['aggregate','excess']:
            result['pad'] = ''
            size = 2**23 + int(mode == 'excess' and page == 'second')
            result['pad'] = 'a' * (size - len(json.dumps(result,separators=(',',':'))))
        send(id=msg['id'],result=result)
        send(id=msg['id'],result={})
Path('closed').touch()
";

fn token() -> CancellationToken {
    CancellationToken::new()
}

struct Fixture {
    _temp: tempfile::TempDir,
    host: Arc<McpHost>,
    server: McpServer,
    marker: String,
}

impl Fixture {
    fn new(mode: &str) -> Self {
        let temp = tempfile::tempdir().expect("fixture");
        let cwd = temp.path().canonicalize().expect("cwd");
        let marker = cwd
            .file_name()
            .expect("generated")
            .to_string_lossy()
            .into_owned();
        let program = format!("program-{marker}");
        let path = cwd.join(&program);
        fs::write(&path, SERVER).expect("server");
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).expect("executable");
        fs::create_dir(cwd.join("work")).expect("work");
        let host = Arc::new(McpHost {
            agent: AgentDir::new(cwd.join("agent")),
            home: cwd.clone(),
            cwd,
            runtime: tokio::runtime::Handle::current(),
            executor: Arc::new(LocalExecutor::new()),
            env: Arc::new(MapEnv::new([("VALUE".into(), "from-env".into())])),
            trusted: false,
        });
        let mut server = McpServer::stdio("local", format!("~/{program}"));
        if let McpTransport::Stdio {
            args,
            env,
            cwd: work,
            ..
        } = &mut server.transport
        {
            *args = vec![
                format!("~/argument-{marker}"),
                mode.into(),
                format!("stderr-{marker}"),
            ];
            *work = Some("work".into());
            for key in ["LEFT", "RIGHT"] {
                env.insert(
                    key.into(),
                    json!("!echo run >> expressions; echo noise >&2; echo ok"),
                );
            }
            env.insert("EXTRA".into(), json!("${VALUE}"));
        }
        Self {
            _temp: temp,
            host,
            server,
            marker,
        }
    }

    fn assert_reaped(&self) {
        let starts = fs::read_to_string(self.host.cwd.join("work/starts")).expect("processes");
        for line in starts.lines() {
            let pid =
                rustix::process::Pid::from_raw(line.parse().expect("PID")).expect("positive PID");
            assert_eq!(
                rustix::process::test_kill_process(pid),
                Err(rustix::io::Errno::SRCH),
                "reap before close returns"
            );
        }
    }

    fn connection(&self) -> McpConnection {
        McpConnection::new(Arc::clone(&self.host), self.server.clone()).expect("handle")
    }
}

/// parity: MCP-TRANSPORT
#[tokio::test]
async fn process_lifecycle() {
    let fixture = Fixture::new("normal");
    assert!(
        !format!("{:?}", fixture.server).contains(&fixture.marker),
        "command and arguments must be private"
    );
    let host = &fixture.host;
    let connection = fixture.connection();
    assert_eq!(connection.state(), ConnectionState::Disconnected);
    let expressions = host.cwd.join("expressions");
    assert!(!expressions.exists());
    let (one, two) = tokio::join!(connection.connect(token()), connection.connect(token()));
    one.expect("initialize");
    two.expect("shared opening");
    assert_eq!(connection.state(), ConnectionState::Connected);
    assert_eq!(
        fs::read_to_string(&expressions).expect("expression"),
        "run\n"
    );
    assert_eq!(
        fs::read_to_string(host.cwd.join("work/starts"))
            .expect("starts")
            .lines()
            .count(),
        1
    );
    let tools = connection.list_tools(token()).await.expect("all pages");
    assert_eq!(
        tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    let args = Map::from_iter([("test".into(), json!(42))]);
    let response = connection
        .call_tool("echo", args, token())
        .await
        .expect("tool");
    assert_eq!(response.content.len(), 1);
    let error = connection
        .call_tool("reject", Map::new(), token())
        .await
        .expect_err("explicit rejection");
    assert_eq!(error, McpError::Protocol);
    assert!(!format!("{error:?} {error} {connection:?}").contains(&fixture.marker));
    assert_eq!(connection.state(), ConnectionState::Connected);
    connection.close().await.expect("close");
    assert!(host.cwd.join("work/closed").exists());
    fixture.assert_reaped();
    connection.close().await.expect("idempotent");
    assert_eq!(connection.state(), ConnectionState::Closed);
    assert_eq!(connection.connect(token()).await, Err(McpError::Closed));
    real_timeout().await;
    invalid_inputs().await;
    uncertain_effect().await;
    boundaries().await;
    controlled::interleavings().await;
}

#[tokio::test]
async fn process_lifecycle_closed_stdin() {
    for reconnect in [true, false] {
        let fixture = Fixture::new("closed-stdin");
        let client = fixture.connection();
        let tools = client
            .list_tools(token())
            .await
            .expect("list after stdin closed");
        assert_eq!(tools, []);
        let error = client
            .call_tool("effect", Map::new(), token())
            .await
            .expect_err("lost dispatch");
        assert_eq!(error, McpError::OutcomeUnknown { request_id: 3 });
        assert_eq!(client.state(), ConnectionState::Disconnected);
        if reconnect {
            let first = client.connect(token()).await;
            let second = client.connect(token()).await;
            assert_eq!((first, second), (Ok(()), Ok(())), "one fresh generation");
            let args = Map::from_iter([("test".into(), json!(42))]);
            client
                .call_tool("echo", args, token())
                .await
                .expect("usable replacement");
        }
        client.close().await.expect("confirmed cleanup");
        fixture.assert_reaped();
        let work = fixture.host.cwd.join("work");
        assert!(
            !work.join("effects").exists(),
            "never replay the uncertain call"
        );
        let starts = fs::read_to_string(work.join("starts")).expect("starts");
        assert_eq!(starts.lines().count(), 1 + usize::from(reconnect));
    }
}

#[tokio::test]
async fn process_lifecycle_inherited_stderr() {
    let fixture = Fixture::new("normal");
    let client = fixture.connection();
    let args = Map::from_iter([("test".into(), json!(42))]);
    let result = client
        .call_tool("hold", args, token())
        .await
        .expect("reply");
    assert_eq!(result.content.len(), 1);
    let pid = fs::read_to_string(fixture.host.cwd.join("work/helper")).expect("helper");
    let helper = rustix::process::Pid::from_raw(pid.parse().expect("pid")).expect("positive");
    let close = tokio::time::timeout(std::time::Duration::from_secs(3), client.close()).await;
    rustix::process::kill_process(helper, rustix::process::Signal::KILL)
        .expect("helper still held stderr");
    close
        .expect("inherited stderr must not delay shutdown")
        .expect("cleanup");
    fixture.assert_reaped();
}

async fn real_timeout() {
    let mut fixture = Fixture::new("stall");
    fixture.server.timeout_seconds = 5.0;
    if let McpTransport::Stdio { cwd, .. } = &mut fixture.server.transport {
        *cwd = Some("~/work".into());
    }
    let client = fixture.connection();
    client.connect(token()).await.expect("server ready");
    tokio::time::pause();
    let list = client.list_tools(token());
    tokio::pin!(list);
    assert!(futures::poll!(&mut list).is_pending(), "dispatched");
    tokio::time::advance(std::time::Duration::from_secs(6)).await;
    assert!(
        matches!(
            futures::poll!(&mut list),
            std::task::Poll::Ready(Err(McpError::Timeout))
        ),
        "configured idle interval"
    );
    tokio::time::resume();
    client.close().await.expect("cleanup");
    fixture.assert_reaped();
}

async fn invalid_inputs() {
    for (mode, expected) in [
        ("bad", McpError::Protocol),
        ("exit", McpError::Transport),
        ("repeat", McpError::Protocol),
    ] {
        let case = Fixture::new(mode);
        let client = case.connection();
        let error = client.list_tools(token()).await.expect_err("failure");
        assert_eq!(error, expected, "classify {mode}");
        assert!(
            !format!("{error:?} {error}").contains(&case.marker),
            "redact server output"
        );
        client.close().await.expect("cleanup");
    }
    let mut case = Fixture::new("normal");
    for index in 0..6 {
        let mut invalid = case.server.clone();
        match index {
            0 => invalid.project = true,
            1 => invalid.enabled = false,
            2 => invalid.protocol = McpProtocol::Stateless,
            3 => invalid.timeout_seconds = f64::MAX,
            4 => invalid.override_path = Some("project".into()),
            _ => invalid.name.clear(),
        }
        assert!(
            matches!(
                McpConnection::new(Arc::clone(&case.host), invalid),
                Err(McpError::Config)
            ),
            "reject invalid definition {index}"
        );
    }
    assert!(
        !case.host.cwd.join("expressions").exists(),
        "no expression before validation"
    );
    if let McpTransport::Stdio { command, .. } = &mut case.server.transport {
        *command = "missing command".into();
    }
    let client = case.connection();
    assert_eq!(
        client.connect(token()).await,
        Err(McpError::Transport),
        "lookup failure"
    );
    assert_eq!(
        client.state(),
        ConnectionState::Disconnected,
        "failed opening"
    );
    for value in ["$ABSENT", "!head -c 1048577 /dev/zero | tr '\\0' x"] {
        if let McpTransport::Stdio { env, .. } = &mut case.server.transport {
            env.insert("LEFT".into(), json!(value));
        }
        assert_eq!(
            case.connection().connect(token()).await,
            Err(McpError::Config),
            "missing or oversized resolution"
        );
    }
}

async fn uncertain_effect() {
    let fixture = Fixture::new("normal");
    let client = fixture.connection();
    let cancelled = token();
    cancelled.cancel();
    assert_eq!(
        client
            .call_tool("effect", Map::new(), cancelled)
            .await
            .expect_err("cancel"),
        McpError::Cancelled,
        "safe pre-dispatch cancellation"
    );
    assert!(
        !fixture.host.cwd.join("expressions").exists(),
        "no start on cancellation"
    );
    let error = client
        .call_tool("effect", Map::new(), token())
        .await
        .expect_err("lost reply");
    assert_eq!(
        error,
        McpError::OutcomeUnknown { request_id: 2 },
        "preserve original dispatch"
    );
    assert_eq!(
        client.state(),
        ConnectionState::Disconnected,
        "retire generation"
    );
    client.list_tools(token()).await.expect("fresh generation");
    client.close().await.expect("reap");
    fixture.assert_reaped();
    let work = fixture.host.cwd.join("work");
    assert_eq!(
        fs::read_to_string(work.join("effects")).expect("committed"),
        "2\n",
        "no replay"
    );
    assert_eq!(
        fs::read_to_string(work.join("starts"))
            .expect("processes")
            .lines()
            .count(),
        2,
        "only explicit restart"
    );
    assert_eq!(
        fs::read_to_string(fixture.host.cwd.join("expressions")).expect("cache"),
        "run\n",
        "cache belongs to the connection"
    );
}

async fn boundaries() {
    for mode in ["limit", "over", "aggregate", "excess"] {
        let fixture = Fixture::new(mode);
        let client = fixture.connection();
        let result = client.list_tools(token()).await;
        if matches!(mode, "limit" | "aggregate") {
            assert_eq!(result.expect("inclusive bytes").len(), 2, "{mode}");
        } else {
            assert_eq!(
                result.expect_err("one byte over"),
                McpError::Protocol,
                "{mode}"
            );
        }
        client.close().await.expect("cleanup");
    }
}

mod controlled;
