//! Behaviour tests for streaming reads and cancellation.

use std::io::Write as _;
use std::sync::Arc;

use futures::StreamExt as _;
use ovo_agent::{AgentTool as _, ToolCallRequest, ToolRunEvent};
use ovo_tools::{LocalExecutor, ReadTool, ToolContext};
use serde_json::json;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn read_large_single_line_does_not_materialize_or_truncate_it() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("large.txt");
    let size = 100 * 1024 * 1024u64;
    let mut file = std::fs::File::create(&path).expect("create");
    file.write_all(b"x").expect("write");
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(size - 1)).expect("seek");
    file.write_all(b"y").expect("write end");
    drop(file);
    let context = ToolContext::new(temp.path().to_path_buf(), Arc::new(LocalExecutor::new()))
        .expect("context");
    let tool = ReadTool::new(&context);
    let mut run = tool.execute(ToolCallRequest::new(
        "call".into(),
        json!({"path": "large.txt"}),
        CancellationToken::new(),
    ));
    let mut text = None;
    while let Some(event) = run.next().await {
        if let ToolRunEvent::Finished(Ok(result)) = event {
            text = result.content.iter().find_map(|block| match block {
                ovo_ai::types::content::UserContentBlock::Text(text) => Some(text.text.clone()),
                _ => None,
            });
        }
    }
    let text = text.expect("read result");
    assert!(
        text.starts_with("[Line 1 is 100.0MB, exceeds 50.0KB limit. Use bash: sed -n '1p' large.txt | head -c 51200]"),
        "{text}"
    );
}

#[tokio::test]
async fn read_fifo_cancels_promptly_while_open_is_pending() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("fifo");
    let status = std::process::Command::new("mkfifo")
        .arg(&path)
        .status()
        .expect("mkfifo");
    assert!(status.success());
    let context = ToolContext::new(temp.path().to_path_buf(), Arc::new(LocalExecutor::new()))
        .expect("context");
    let tool = ReadTool::new(&context);
    let token = CancellationToken::new();
    let run = tool.execute(ToolCallRequest::new(
        "call".into(),
        json!({"path": "fifo"}),
        token.clone(),
    ));
    let start = std::time::Instant::now();
    let execute = tokio::spawn(async move {
        let mut run = run;
        while let Some(event) = run.next().await {
            if let ToolRunEvent::Finished(result) = event {
                return result;
            }
        }
        panic!("run ended without finish")
    });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    token.cancel();
    let result = tokio::time::timeout(std::time::Duration::from_millis(500), execute)
        .await
        .expect("prompt cancellation")
        .expect("join");
    let error = result.expect_err("cancelled read");
    assert_eq!(error.to_string(), "Operation aborted");
    assert!(start.elapsed() < std::time::Duration::from_millis(500));
}
