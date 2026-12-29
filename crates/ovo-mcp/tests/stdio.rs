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
use serde_json::json;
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
    elif method == 'tools/list':
        assert ready
        page = msg['params'].get('cursor', 'first')
        result = {'tools':[dict(name=page,inputSchema={'type':'object'})]}
        if page == 'first' or mode == 'repeat': result['nextCursor'] = 'second'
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
    connection.close().await.expect("close");
    assert!(host.cwd.join("work/closed").exists());
    connection.close().await.expect("idempotent");
    assert_eq!(connection.state(), ConnectionState::Closed);
    assert_eq!(connection.connect(token()).await, Err(McpError::Closed));
    for (mode, expected) in [
        ("bad", McpError::Protocol),
        ("exit", McpError::Transport),
        ("repeat", McpError::Protocol),
    ] {
        let case = Fixture::new(mode);
        let client = case.connection();
        let error = client.list_tools(token()).await.expect_err("failure");
        assert_eq!(error, expected);
        assert!(!format!("{error:?} {error}").contains(&case.marker));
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
        assert!(matches!(
            McpConnection::new(Arc::clone(&case.host), invalid),
            Err(McpError::Config)
        ));
    }
    assert!(!case.host.cwd.join("expressions").exists());
    if let McpTransport::Stdio { command, .. } = &mut case.server.transport {
        *command = "missing command".into();
    }
    let client = case.connection();
    assert_eq!(client.connect(token()).await, Err(McpError::Transport));
    assert_eq!(client.state(), ConnectionState::Disconnected);
}
