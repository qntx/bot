# ovo-mcp

Use `McpConnection` to run an approved local MCP program over stdio. Build `McpHost` with the session’s working directory, trust decision and policy-bound executor. Both the server and `!` expressions in its environment can execute commands.

Given an `Arc<McpHost>` and an enabled `McpServer` from `ovo-config`:

```rust
use ovo_mcp::McpConnection;
use tokio_util::sync::CancellationToken;

let connection = McpConnection::new(host, server)?;
let signal = CancellationToken::new();
let result = async {
    connection.connect(signal.clone()).await?;
    connection.list_tools(signal).await
}.await;
connection.close().await?;
let tools = result?;
```

Construction performs no I/O. Await `close` even on failure to finish process cleanup before switching sessions.
