// Ported from earendil-works/pi packages/coding-agent/test/file-mutation-queue.test.ts (MIT).
//! `FileMutationQueue` behaviour tests (upstream test/file-mutation-queue.test.ts).
//!
//! parity: TOOLS-MUTATION-QUEUE
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt as _;
use ovo_agent::{AgentTool, ToolCallRequest, ToolRunEvent};
use ovo_tools::{EditTool, FileMutationQueue, ToolContext, WriteTool};
use serde_json::json;
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

use crate::support::DummyExecutor;

async fn finish_tool(
    tool: Arc<dyn AgentTool>,
    params: serde_json::Value,
    token: CancellationToken,
) -> Result<ovo_agent::AgentToolResult, String> {
    let mut run = tool.execute(ToolCallRequest::new(String::from("call"), params, token));
    while let Some(item) = run.next().await {
        if let ToolRunEvent::Finished(result) = item {
            return result.map_err(|error| error.to_string());
        }
    }
    panic!("tool finished without result")
}

fn context(dir: &TempDir) -> ToolContext {
    ToolContext::new(
        dir.path().canonicalize().expect("canonical"),
        Arc::new(DummyExecutor),
    )
    .expect("context")
}

#[tokio::test(flavor = "multi_thread")]
async fn same_file_operations_are_serialized() {
    let queue = FileMutationQueue::new();
    let order = Arc::new(Mutex::new(Vec::new()));
    let path = std::env::temp_dir().join(format!("ovo-queue-same-{}", std::process::id()));
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let first = {
        let queue = queue.clone();
        let order = Arc::clone(&order);
        let path = path.clone();
        tokio::spawn(async move {
            queue
                .run(&path, async move {
                    order.lock().expect("order").push("first:start");
                    started_tx.send(()).expect("signal start");
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    order.lock().expect("order").push("first:end");
                })
                .await
                .expect("first queue");
        })
    };
    // The second operation registers only once the first holds the queue.
    started_rx.await.expect("first started");
    let second = {
        let queue = queue.clone();
        let order = Arc::clone(&order);
        let path = path.clone();
        tokio::spawn(async move {
            queue
                .run(&path, async move {
                    order.lock().expect("order").push("second:start");
                    order.lock().expect("order").push("second:end");
                })
                .await
                .expect("second queue");
        })
    };
    first.await.expect("first task");
    second.await.expect("second task");
    assert_eq!(
        *order.lock().expect("order"),
        vec!["first:start", "first:end", "second:start", "second:end"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn different_files_run_in_parallel() {
    let queue = FileMutationQueue::new();
    let order = Arc::new(Mutex::new(Vec::new()));
    let base = std::env::temp_dir().join(format!("ovo-queue-different-{}", std::process::id()));
    let run = |suffix: &'static str| {
        let queue = queue.clone();
        let order = Arc::clone(&order);
        let path = base.with_file_name(format!(
            "{}-{suffix}",
            base.file_name().expect("name").to_string_lossy()
        ));
        tokio::spawn(async move {
            queue
                .run(&path, async move {
                    order.lock().expect("order").push(format!("{suffix}:start"));
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    order.lock().expect("order").push(format!("{suffix}:end"));
                })
                .await
                .expect("queue");
        })
    };
    let a = run("a");
    let b = run("b");
    a.await.expect("a");
    b.await.expect("b");
    let order = order.lock().expect("order");
    let pos = |value: &str| {
        order
            .iter()
            .position(|entry| entry == value)
            .expect("position")
    };
    assert!(pos("b:start") < pos("a:end") || pos("a:start") < pos("b:end"));
}

#[tokio::test(flavor = "multi_thread")]
async fn symlink_aliases_share_a_queue() {
    let temp = tempfile::tempdir().expect("tempdir");
    let target = temp.path().join("target.txt");
    let alias = temp.path().join("alias.txt");
    std::fs::write(&target, "hello\n").expect("target");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target, &alias).expect("symlink");
    let queue = FileMutationQueue::new();
    let order = Arc::new(Mutex::new(Vec::new()));
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let first = {
        let queue = queue.clone();
        let order = Arc::clone(&order);
        let target = target.clone();
        tokio::spawn(async move {
            queue
                .run(&target, async move {
                    order.lock().expect("order").push("target:start");
                    started_tx.send(()).expect("signal start");
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    order.lock().expect("order").push("target:end");
                })
                .await
                .expect("target queue");
        })
    };
    // The second operation registers only once the first holds the queue.
    started_rx.await.expect("first started");
    let second = {
        let queue = queue.clone();
        let order = Arc::clone(&order);
        tokio::spawn(async move {
            queue
                .run(&alias, async move {
                    order.lock().expect("order").push("alias:start");
                    order.lock().expect("order").push("alias:end");
                })
                .await
                .expect("alias queue");
        })
    };
    first.await.expect("target task");
    second.await.expect("alias task");
    assert_eq!(
        *order.lock().expect("order"),
        vec!["target:start", "target:end", "alias:start", "alias:end"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn two_parallel_edits_on_one_file_are_both_applied() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("parallel-edit.txt");
    std::fs::write(&path, "alpha\nbeta\ngamma\n").expect("file");
    let ctx = context(&temp);
    let queue = ctx.mutation_queue.clone();
    let edit_a = Arc::new(EditTool::new(
        &ctx.clone().with_mutation_queue(queue.clone()),
    ));
    let edit_b = Arc::new(EditTool::new(&ctx.with_mutation_queue(queue)));
    let name = path.to_string_lossy().into_owned();
    let (a, b) = tokio::join!(
        finish_tool(
            edit_a,
            json!({"path":name,"edits":[{"oldText":"alpha","newText":"ALPHA"}]}),
            CancellationToken::new()
        ),
        finish_tool(
            edit_b,
            json!({"path":name,"edits":[{"oldText":"beta","newText":"BETA"}]}),
            CancellationToken::new()
        ),
    );
    a.expect("first edit");
    b.expect("second edit");
    assert_eq!(
        std::fs::read_to_string(&path).expect("read"),
        "ALPHA\nBETA\ngamma\n"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn edit_and_write_share_the_queue() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("mixed.txt");
    std::fs::write(&path, format!("original\n{}", "filler\n".repeat(100_000))).expect("file");
    let ctx = context(&temp);
    let edit = Arc::new(EditTool::new(&ctx));
    let write = Arc::new(WriteTool::new(&ctx));
    let name = path.to_string_lossy().into_owned();
    let edit_run = tokio::spawn(finish_tool(
        edit,
        json!({"path":name,"edits":[{"oldText":"original","newText":"edited"}]}),
        CancellationToken::new(),
    ));
    tokio::time::sleep(Duration::from_millis(20)).await;
    let write_run = tokio::spawn(finish_tool(
        write,
        json!({"path":name,"content":"replacement\n"}),
        CancellationToken::new(),
    ));
    edit_run.await.expect("edit task").expect("edit");
    write_run.await.expect("write task").expect("write");
    assert_eq!(
        std::fs::read_to_string(&path).expect("read"),
        "replacement\n"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_aborted_mutation_keeps_the_queue_locked_until_it_settles() {
    let queue = FileMutationQueue::new();
    let path = std::env::temp_dir().join(format!("ovo-queue-abort-{}", std::process::id()));
    let token = CancellationToken::new();
    let started = Arc::new(tokio::sync::Notify::new());
    let settle = Arc::new(tokio::sync::Notify::new());
    let first = {
        let queue = queue.clone();
        let path = path.clone();
        let token = token.clone();
        let started = Arc::clone(&started);
        let settle = Arc::clone(&settle);
        tokio::spawn(async move {
            queue
                .run(&path, async move {
                    started.notify_one();
                    settle.notified().await;
                    if token.is_cancelled() {
                        Err("Operation aborted")
                    } else {
                        Ok(())
                    }
                })
                .await
                .expect("queue")
        })
    };
    started.notified().await;
    token.cancel();
    let second_started = Arc::new(tokio::sync::Notify::new());
    let second = {
        let queue = queue.clone();
        let path = path.clone();
        let second_started = Arc::clone(&second_started);
        tokio::spawn(async move {
            queue
                .run(&path, async move {
                    second_started.notify_one();
                })
                .await
                .expect("queue");
        })
    };
    assert!(
        tokio::time::timeout(Duration::from_millis(20), second_started.notified())
            .await
            .is_err()
    );
    settle.notify_one();
    assert_eq!(first.await.expect("first task"), Err("Operation aborted"));
    second.await.expect("second task");
}

#[cfg(unix)]
fn make_fifo(path: &std::path::Path) {
    let status = std::process::Command::new("mkfifo")
        .arg(path)
        .status()
        .expect("mkfifo spawn");
    assert!(status.success());
}

#[cfg(unix)]
async fn open_fifo_read_end(path: &std::path::Path) -> std::fs::File {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || std::fs::File::open(path).expect("open fifo read end"))
        .await
        .expect("open fifo task")
}

#[cfg(unix)]
async fn drain_bytes(mut file: std::fs::File, count: usize) -> std::fs::File {
    tokio::task::spawn_blocking(move || {
        use std::io::Read as _;
        let mut remaining = count;
        let mut buffer = [0u8; 8192];
        while remaining > 0 {
            let read = file.read(&mut buffer).expect("drain read");
            assert!(read > 0);
            remaining = remaining.saturating_sub(read);
        }
        file
    })
    .await
    .expect("drain task")
}

#[cfg(unix)]
async fn read_one_byte(mut file: std::fs::File) -> (std::fs::File, u8) {
    tokio::task::spawn_blocking(move || {
        use std::io::Read as _;
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).expect("first payload byte");
        (file, buffer[0])
    })
    .await
    .expect("read task")
}

/// An aborted write keeps its mutation-queue slot while the in-flight FIFO
/// write is still blocked. Tool filesystem operations are not injectable, so
/// the pipe buffer is the controlled in-flight operation.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn aborted_write_keeps_queue_locked_until_fs_write_settles() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("abort-write.fifo");
    make_fifo(&path);
    let ctx = context(&temp);
    let write = Arc::new(WriteTool::new(&ctx));
    let name = path.to_string_lossy().into_owned();
    let token = CancellationToken::new();
    let first = tokio::spawn(finish_tool(
        Arc::clone(&write) as Arc<dyn AgentTool>,
        json!({"path":name,"content":"x".repeat(200_000)}),
        token.clone(),
    ));
    let read_end = open_fifo_read_end(&path).await;
    let (read_end, first_byte) = read_one_byte(read_end).await;
    assert_eq!(first_byte, b'x');
    token.cancel();
    let mut second = tokio::spawn(finish_tool(
        write as Arc<dyn AgentTool>,
        json!({"path":name,"content":"second\n"}),
        CancellationToken::new(),
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut second)
            .await
            .is_err()
    );
    let read_end = drain_bytes(read_end, 200_000 - 1).await;
    let first_result = first.await.expect("first task");
    assert_eq!(first_result.err().as_deref(), Some("Operation aborted"));
    second.await.expect("second task").expect("second write");
    drop(read_end);
}

/// An aborted edit keeps its mutation-queue slot while its in-flight write is
/// blocked. The edit first reads the small FIFO content, then writes a large
/// replacement back to the same FIFO.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn aborted_edit_keeps_queue_locked_until_fs_write_settles() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("abort-edit.fifo");
    make_fifo(&path);
    let ctx = context(&temp);
    let edit = Arc::new(EditTool::new(&ctx));
    let write = Arc::new(WriteTool::new(&ctx));
    let name = path.to_string_lossy().into_owned();
    let writer_path = path.clone();
    let input_writer = tokio::task::spawn_blocking(move || {
        std::fs::write(writer_path, "alpha\nbeta\n").expect("write fifo input");
    });
    let token = CancellationToken::new();
    let large = "y".repeat(200_000);
    let first = tokio::spawn(finish_tool(
        edit as Arc<dyn AgentTool>,
        json!({"path":name,"edits":[{"oldText":"alpha","newText":large}]}),
        token.clone(),
    ));
    input_writer.await.expect("input writer task");
    let read_end = open_fifo_read_end(&path).await;
    let (read_end, first_byte) = read_one_byte(read_end).await;
    assert_eq!(first_byte, b'y');
    token.cancel();
    let mut second = tokio::spawn(finish_tool(
        write as Arc<dyn AgentTool>,
        json!({"path":name,"content":"second\n"}),
        CancellationToken::new(),
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut second)
            .await
            .is_err()
    );
    let read_end = drain_bytes(read_end, 200_006 - 1).await;
    let first_result = first.await.expect("first task");
    assert_eq!(first_result.err().as_deref(), Some("Operation aborted"));
    second.await.expect("second task").expect("second write");
    drop(read_end);
}

#[tokio::test]
async fn lexical_aliases_of_a_missing_file_share_a_queue() {
    let temp = tempfile::tempdir().expect("tempdir");
    let missing = temp.path().join("missing");
    let alias = temp.path().join("sub/../missing");
    let queue = FileMutationQueue::new();
    let gate = Arc::new(tokio::sync::Notify::new());
    let first = tokio::spawn({
        let queue = queue.clone();
        let missing = missing.clone();
        let gate = gate.clone();
        async move {
            queue
                .run(&missing, async move {
                    gate.notified().await;
                })
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let second = tokio::spawn({
        let queue = queue.clone();
        let alias = alias.clone();
        async move { queue.run(&alias, async move {}).await }
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!second.is_finished(), "lexical alias bypassed the queue");
    gate.notify_one();
    first.await.expect("first task").expect("first queue");
    tokio::time::timeout(Duration::from_secs(1), second)
        .await
        .expect("second finishes")
        .expect("second task")
        .expect("second queue");
}

#[tokio::test]
async fn dropped_waiting_run_releases_same_file_queue() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("file");
    std::fs::write(&path, "x").expect("write");
    let queue = FileMutationQueue::new();
    let first_gate = Arc::new(tokio::sync::Notify::new());
    let first = tokio::spawn({
        let queue = queue.clone();
        let path = path.clone();
        let gate = first_gate.clone();
        async move {
            queue
                .run(&path, async move {
                    gate.notified().await;
                })
                .await
        }
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let second = tokio::spawn({
        let queue = queue.clone();
        let path = path.clone();
        async move { queue.run(&path, async move {}).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    second.abort();
    let _ = second.await;
    let third = tokio::spawn({
        let queue = queue.clone();
        let path = path.clone();
        async move { queue.run(&path, async move {}).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert!(!third.is_finished(), "third bypassed the running first");
    first_gate.notify_one();
    first.await.expect("first").expect("first queue");
    tokio::time::timeout(std::time::Duration::from_secs(1), third)
        .await
        .expect("next run proceeds")
        .expect("next task")
        .expect("next queue");
}

#[tokio::test]
async fn dropped_running_run_releases_same_file_queue() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("file");
    std::fs::write(&path, "x").expect("write");
    let queue = FileMutationQueue::new();
    let running = tokio::spawn({
        let queue = queue.clone();
        let path = path.clone();
        async move {
            queue
                .run(&path, async move {
                    tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                })
                .await
        }
    });
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    running.abort();
    let _ = running.await;
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        queue.run(&path, async move {}),
    )
    .await
    .expect("next run proceeds")
    .expect("next queue");
}
