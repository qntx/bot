//! `SESSION-EXPORT`: self-contained offline HTML export snapshot, viewer safety,
//! live-only system prompt and tools, owner-only `0600` atomic writes, and
//! alias/non-regular/error guards.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ovo_agent::AgentMessage;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::UserMessage;
use ovo_harness::export::{ExportError, export_from_file};
use ovo_session::{
    CreateOptions, NewEntry, NewSessionOptions, Session, SessionManager, SessionStore,
    SystemSources,
};
use serde_json::{Value, json};

fn extract_session_data(html: &str) -> Value {
    let start_marker = r#"<script id="session-data" type="application/json">"#;
    let start = html
        .find(start_marker)
        .expect("session-data script tag present")
        + start_marker.len();
    let end = html[start..]
        .find("</script>")
        .expect("session-data closing tag present");
    let encoded = html[start..start + end].trim();
    let bytes = BASE64.decode(encoded).expect("valid base64 session-data");
    let json_text = String::from_utf8(bytes).expect("valid UTF-8 session-data");
    ovo_ai::json::from_str::<Value>(&json_text).expect("valid JSON session-data")
}

fn write_branched_session(path: &Path, cwd: &Path) -> (String, Vec<Value>) {
    let cwd_str = cwd.to_string_lossy().into_owned();
    let header = json!({
        "type": "session",
        "version": 3,
        "id": "export-html-test-1",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "cwd": cwd_str,
    });
    let entries = vec![
        json!({
            "type": "message",
            "id": "e1",
            "parentId": null,
            "timestamp": "2026-01-01T00:00:01.000Z",
            "message": {
                "role": "user",
                "content": "hello </script><script>window.__xss=1</script> 你好",
                "timestamp": 1_767_225_601_000_i64,
            }
        }),
        json!({
            "type": "message",
            "id": "e2",
            "parentId": "e1",
            "timestamp": "2026-01-01T00:00:02.000Z",
            "message": {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "checking <img src=x onerror=alert(1)>" },
                    { "type": "text", "text": "running tool" },
                    { "type": "toolCall", "id": "call_1", "name": "read", "arguments": { "path": "README.md" } }
                ],
                "api": "faux",
                "provider": "faux",
                "model": "faux-1",
                "usage": { "input": 10, "output": 20, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 30, "cost": { "input": 0.01, "output": 0.02, "cacheRead": 0, "cacheWrite": 0, "total": 0.03 } },
                "stopReason": "toolUse",
                "timestamp": 1_767_225_602_000_i64,
            }
        }),
        json!({
            "type": "message",
            "id": "e3",
            "parentId": "e2",
            "timestamp": "2026-01-01T00:00:03.000Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_1",
                "toolName": "read",
                "content": [{ "type": "text", "text": "tool output \u{001b}[31mred\u{001b}[0m" }],
                "isError": false,
                "timestamp": 1_767_225_603_000_i64,
            }
        }),
        json!({
            "type": "message",
            "id": "e4",
            "parentId": "e1",
            "timestamp": "2026-01-01T00:00:04.000Z",
            "message": {
                "role": "user",
                "content": "alternate branch",
                "timestamp": 1_767_225_604_000_i64,
            }
        }),
        json!({
            "type": "label",
            "id": "e5",
            "parentId": "e4",
            "timestamp": "2026-01-01T00:00:05.000Z",
            "targetId": "e4",
            "label": "bookmark",
        }),
        json!({
            "type": "session_info",
            "id": "e6",
            "parentId": "e5",
            "timestamp": "2026-01-01T00:00:06.000Z",
            "name": "Branched session",
        }),
    ];
    let mut jsonl = format!("{}\n", ovo_ai::json::to_string(&header).expect("header"));
    for entry in &entries {
        jsonl.push_str(&ovo_ai::json::to_string(entry).expect("entry"));
        jsonl.push('\n');
    }
    fs::write(path, jsonl).expect("write session file");
    ("e6".to_owned(), entries)
}

fn assert_viewer_contract(html: &str) {
    for required in [
        r#"id="hamburger""#,
        r#"id="sidebar""#,
        r#"id="sidebar-overlay""#,
        r#"id="tree-search""#,
        r#"id="tree-container""#,
        r#"id="tree-status""#,
        r#"id="content""#,
        r#"id="header-container""#,
        r#"id="messages""#,
        r#"id="image-modal""#,
        r#"id="modal-image""#,
        r#"id="session-data""#,
        r#"data-filter="default""#,
        r#"data-filter="no-tools""#,
        r#"data-filter="user-only""#,
        r#"data-filter="labeled-only""#,
        r#"data-filter="all""#,
    ] {
        assert!(html.contains(required), "missing viewer marker: {required}");
    }
    assert!(
        !html.contains("<link ") && !html.contains("<script src="),
        "exported HTML must be self-contained with no external links or scripts"
    );
    assert!(
        !html.contains("https://") && !html.contains("http://"),
        "exported HTML must not reference remote URLs"
    );
    assert!(
        !html.contains("window.__xss=1") && !html.contains("onerror=alert(1)"),
        "hostile payloads must not appear raw outside base64 session-data"
    );
    assert!(
        !html.contains(".innerHTML"),
        "viewer JS must render text inertly without innerHTML"
    );
}

/// parity: SESSION-EXPORT
#[tokio::test]
async fn html_snapshot_matches_pi() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cwd = dir.path().join("project");
    fs::create_dir_all(&cwd).expect("mkdir cwd");
    let session_path = dir.path().join("sample-session.jsonl");
    let (expected_leaf, expected_entries) = write_branched_session(&session_path, &cwd);
    let original_bytes = fs::read(&session_path).expect("read original session");

    let default_out = export_from_file(&session_path, None, &cwd).expect("default file export");
    assert_eq!(default_out, cwd.join("ovo-session-sample-session.html"));
    let html = fs::read_to_string(&default_out).expect("read exported html");
    assert_viewer_contract(&html);

    #[cfg(unix)]
    assert_eq!(
        fs::metadata(&default_out)
            .expect("html metadata")
            .permissions()
            .mode()
            & 0o777,
        0o600,
        "exported HTML must be owner-only 0600"
    );

    let snapshot = extract_session_data(&html);
    assert_eq!(snapshot["header"]["id"], "export-html-test-1");
    assert_eq!(snapshot["header"]["version"], 3);
    assert_eq!(snapshot["leafId"], expected_leaf);
    assert_eq!(
        snapshot["entries"].as_array().expect("entries array"),
        &expected_entries
    );
    assert!(
        snapshot.get("systemPrompt").is_none(),
        "file export must omit systemPrompt"
    );
    assert!(
        snapshot.get("tools").is_none(),
        "file export must omit tools"
    );

    let explicit_out = dir.path().join("custom.html");
    let written =
        export_from_file(&session_path, Some(&explicit_out), &cwd).expect("explicit file export");
    assert_eq!(written, explicit_out);
    assert!(explicit_out.exists());

    let missing_path = dir.path().join("missing.jsonl");
    let err = export_from_file(&missing_path, Some(&dir.path().join("out.html")), &cwd)
        .expect_err("missing input must fail");
    assert!(matches!(err, ExportError::FileNotFound(_)), "{err:?}");
    assert_eq!(
        err.to_string(),
        format!("File not found: {}", missing_path.display())
    );
    assert!(!dir.path().join("out.html").exists());

    let alias_err = export_from_file(&session_path, Some(&session_path), &cwd)
        .expect_err("same path alias must fail");
    assert_eq!(alias_err.to_string(), "Output aliases session file");
    assert_eq!(
        fs::read(&session_path).expect("source intact"),
        original_bytes
    );

    let hardlink_path = dir.path().join("session-hardlink.html");
    fs::hard_link(&session_path, &hardlink_path).expect("hardlink");
    let hardlink_err = export_from_file(&session_path, Some(&hardlink_path), &cwd)
        .expect_err("hardlink alias must fail");
    assert_eq!(hardlink_err.to_string(), "Output aliases session file");
    assert_eq!(
        fs::read(&session_path).expect("source intact"),
        original_bytes
    );

    #[cfg(unix)]
    {
        let symlink_path = dir.path().join("session-symlink.html");
        std::os::unix::fs::symlink(&session_path, &symlink_path).expect("symlink");
        let sym_err = export_from_file(&session_path, Some(&symlink_path), &cwd)
            .expect_err("symlink output must fail");
        assert!(
            matches!(
                sym_err,
                ExportError::NonRegularOutput(_) | ExportError::OutputAliasesSource
            ),
            "{sym_err:?}"
        );
        assert_eq!(
            fs::read(&session_path).expect("source intact"),
            original_bytes
        );
    }

    let dir_err = export_from_file(&cwd, Some(&dir.path().join("dir-out.html")), &cwd)
        .expect_err("directory input must fail");
    assert!(
        matches!(dir_err, ExportError::NonRegularInput(_)),
        "{dir_err:?}"
    );
    assert!(!dir.path().join("dir-out.html").exists());

    let target_dir = dir.path().join("existing-dir");
    fs::create_dir_all(&target_dir).expect("mkdir target");
    let out_dir_err = export_from_file(&session_path, Some(&target_dir), &cwd)
        .expect_err("directory output must fail");
    assert!(
        matches!(out_dir_err, ExportError::NonRegularOutput(_)),
        "{out_dir_err:?}"
    );

    #[cfg(unix)]
    {
        let fifo_path = dir.path().join("input.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("mkfifo");
        assert!(status.success(), "mkfifo failed");
        let fifo_err = export_from_file(&fifo_path, Some(&dir.path().join("fifo-out.html")), &cwd)
            .expect_err("FIFO input must fail without blocking");
        assert!(
            matches!(fifo_err, ExportError::NonRegularInput(_)),
            "{fifo_err:?}"
        );
    }

    let target_file = dir.path().join("preserve.html");
    fs::write(&target_file, b"original-bytes").expect("seed target");
    #[cfg(unix)]
    fs::set_permissions(&target_file, fs::Permissions::from_mode(0o644)).expect("chmod");
    let missing_overwrite = export_from_file(&missing_path, Some(&target_file), &cwd)
        .expect_err("missing input must preserve target");
    assert!(matches!(missing_overwrite, ExportError::FileNotFound(_)));
    assert_eq!(
        fs::read(&target_file).expect("read target"),
        b"original-bytes"
    );
    #[cfg(unix)]
    assert_eq!(
        fs::metadata(&target_file)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777,
        0o644
    );

    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    let in_memory_inner = Session::new(
        cwd.to_string_lossy().as_ref(),
        NewSessionOptions::default(),
        Arc::clone(&sources),
    )
    .expect("in-memory session");
    let in_memory = SessionManager::in_memory(in_memory_inner);
    let faux = crate::provider();
    let in_mem_session = crate::runtime_for(&cwd, &faux, in_memory, Arc::clone(&sources)).await;
    let in_mem_err = in_mem_session
        .export_html(Some(&dir.path().join("inmem.html")))
        .await
        .expect_err("in-memory session export must fail");
    assert_eq!(
        in_mem_err.to_string(),
        "Cannot export in-memory session to HTML"
    );
    assert!(!dir.path().join("inmem.html").exists());

    let store = SessionStore::new(dir.path().join("sessions"), Arc::clone(&sources));
    let unstarted = store
        .create(cwd.to_string_lossy().as_ref(), CreateOptions::default())
        .expect("create unstarted");
    let unstarted_session = crate::runtime_for(&cwd, &faux, unstarted, Arc::clone(&sources)).await;
    let unstarted_err = unstarted_session
        .export_html(Some(&dir.path().join("unstarted.html")))
        .await
        .expect_err("unstarted session export must fail");
    assert_eq!(
        unstarted_err.to_string(),
        "Nothing to export yet - start a conversation first"
    );
    assert!(!dir.path().join("unstarted.html").exists());

    let mut live_manager = store
        .create(cwd.to_string_lossy().as_ref(), CreateOptions::default())
        .expect("create live manager");
    live_manager
        .append(NewEntry::Message(AgentMessage::User(UserMessage {
            content: TextOrBlocksWithImages::Text("live export test".to_owned()),
            timestamp: 1,
        })))
        .expect("append live user message");
    let live_file = live_manager
        .session_file()
        .expect("live session file")
        .to_path_buf();
    assert!(live_file.exists(), "live session file persisted");
    let live_session = crate::runtime_for(&cwd, &faux, live_manager, sources).await;
    let live_out = dir.path().join("live.html");
    let live_written = live_session
        .export_html(Some(&live_out))
        .await
        .expect("live session export");
    assert_eq!(live_written, live_out);
    let live_html = fs::read_to_string(&live_out).expect("read live html");
    assert_viewer_contract(&live_html);
    let live_snap = extract_session_data(&live_html);
    assert_eq!(
        live_snap["systemPrompt"].as_str(),
        Some(live_session.system_prompt().as_str())
    );
    let expected_tools = live_session.active_tool_names();
    let exported_tools = live_snap["tools"].as_array().expect("live tools array");
    assert_eq!(exported_tools.len(), expected_tools.len());
    for (tool, expected_name) in exported_tools.iter().zip(&expected_tools) {
        assert_eq!(tool["name"].as_str(), Some(expected_name.as_str()));
        assert!(tool["description"].is_string());
        assert!(tool["parameters"].is_object());
    }
}
