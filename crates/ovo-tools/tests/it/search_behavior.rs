//! Behaviour tests for the process-backed search tools.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use ovo_agent::{AgentTool, ToolCallRequest, ToolRunEvent};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::search_support::{copy_tools, require_or_skip};
use crate::support::CaseRoot;

fn process_running(program: &std::path::Path) -> bool {
    std::process::Command::new("pgrep")
        .args(["-f", &program.to_string_lossy()])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

async fn wait_process(program: &std::path::Path, running: bool) {
    let started = Instant::now();
    while process_running(program) != running {
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "process running={running}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn large_tree(root: &std::path::Path) {
    for dir in 0..80 {
        let directory = root.join(format!("d{dir:03}"));
        std::fs::create_dir_all(&directory).expect("tree dir");
        for file in 0..80 {
            std::fs::write(
                directory.join(format!("f{file:03}.txt")),
                "unrelated filler text\n",
            )
            .expect("tree file");
        }
    }
}

async fn cancel_search(
    tool: Arc<dyn AgentTool>,
    program: std::path::PathBuf,
    params: serde_json::Value,
) {
    let token = CancellationToken::new();
    let call = ToolCallRequest::new(String::from("call-1"), params, token.clone());
    let mut run = tool.execute(call);
    let drain = tokio::spawn(async move {
        while let Some(event) = run.next().await {
            if let ToolRunEvent::Finished(result) = event {
                return result;
            }
        }
        panic!("tool ended without finish")
    });
    wait_process(&program, true).await;
    token.cancel();
    let result = drain.await.expect("drain task");
    assert_eq!(
        result.expect_err("search aborts").to_string(),
        "Operation aborted"
    );
    wait_process(&program, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grep_cancel_kills_ripgrep() {
    let Some(binaries) = require_or_skip() else {
        return;
    };
    let root = CaseRoot::new();
    copy_tools(&root, &binaries);
    large_tree(&root.root.join("work"));
    let context = ovo_tools::ToolContext::new(
        root.root.join("work"),
        Arc::new(ovo_tools::LocalExecutor::new()),
    )
    .expect("context")
    .with_bin_dir(Some(root.root.join("agent/bin")));
    cancel_search(
        Arc::new(ovo_tools::GrepTool::new(&context)),
        root.root.join("agent/bin/rg"),
        json!({"pattern":"definitely-absent-needle"}),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn find_cancel_kills_fd() {
    let Some(binaries) = require_or_skip() else {
        return;
    };
    let root = CaseRoot::new();
    copy_tools(&root, &binaries);
    large_tree(&root.root.join("work"));
    let context = ovo_tools::ToolContext::new(
        root.root.join("work"),
        Arc::new(ovo_tools::LocalExecutor::new()),
    )
    .expect("context")
    .with_bin_dir(Some(root.root.join("agent/bin")));
    cancel_search(
        Arc::new(ovo_tools::FindTool::new(&context)),
        root.root.join("agent/bin/fd"),
        json!({"pattern":"definitely-absent-*.zzz"}),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn find_abort_before_spawn_does_not_start_fd() {
    let Some(binaries) = require_or_skip() else {
        return;
    };
    let root = CaseRoot::new();
    copy_tools(&root, &binaries);
    std::fs::write(root.root.join("work/a.txt"), "x").expect("file");
    let context = ovo_tools::ToolContext::new(
        root.root.join("work"),
        Arc::new(ovo_tools::LocalExecutor::new()),
    )
    .expect("context")
    .with_bin_dir(Some(root.root.join("agent/bin")));
    let tool = ovo_tools::FindTool::new(&context);
    let token = CancellationToken::new();
    token.cancel();
    let mut run = tool.execute(ToolCallRequest::new(
        String::from("call-1"),
        json!({"pattern":"*.txt"}),
        token,
    ));
    while let Some(event) = run.next().await {
        if let ToolRunEvent::Finished(result) = event {
            assert_eq!(
                result.expect_err("pre-aborted").to_string(),
                "Operation aborted"
            );
            assert!(!process_running(&root.root.join("agent/bin/fd")));
            return;
        }
    }
    panic!("tool ended without finish");
}
