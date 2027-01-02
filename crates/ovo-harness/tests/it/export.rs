//! `SESSION-EXPORT`: self-contained offline HTML export snapshot, viewer safety,
//! live-only system prompt and tools, owner-only `0600` atomic writes, and
//! alias/non-regular/error guards.

use std::fmt::Write as _;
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
    CreateOptions, NewEntry, NewSessionOptions, OpenOptions, Session, SessionManager, SessionStore,
    SystemSources,
};
use proptest::prelude::*;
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
    in_mem_session.close().await;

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
    unstarted_session.close().await;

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
    live_session.close().await;
}

fn assert_invalid_session_export(path: &Path, cwd: &Path, content: &str, expect_exact_msg: bool) {
    fs::write(path, content).expect("write invalid session");
    let out = cwd.join("should-not-exist.html");
    let err = export_from_file(path, Some(&out), cwd).expect_err("invalid header must fail");
    assert!(
        matches!(err, ExportError::InvalidSession(_)),
        "expected InvalidSession for {content:?}, got {err:?}"
    );
    if expect_exact_msg {
        assert_eq!(
            err.to_string(),
            format!(
                "Session file is not a valid {} session: {}",
                ovo_config::APP_NAME,
                path.display()
            ),
            "unexpected invalid-session error text for {content:?}"
        );
    }
    assert!(!out.exists(), "must not create output for {content:?}");
}

#[test]
fn file_export_rejects_invalid_or_nonfirst_session_headers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cwd = dir.path();
    let bad = cwd.join("bad.jsonl");
    let valid_tail = "{\"type\":\"session\",\"version\":3,\"id\":\"s1\",\"cwd\":\"/tmp\"}\n";

    for content in [
        "{\"type\":\"session\",\"version\":1}\n".to_owned(),
        "{\"type\":\"session\",\"version\":3}\n".to_owned(),
        "{\"type\":\"session\",\"version\":3,\"id\":42}\n".to_owned(),
        format!("5\n{valid_tail}"),
        format!("{{\"type\":\"message\",\"id\":\"m1\"}}\n{valid_tail}"),
        String::new(),
        "   \n\t\n".to_owned(),
    ] {
        assert_invalid_session_export(&bad, cwd, &content, true);
    }

    assert_invalid_session_export(
        &bad,
        cwd,
        "{\"type\":\"session\",\"version\":1,\"id\":\"s1\",\"cwd\":\"/tmp\"}\n",
        false,
    );

    let prefixed = cwd.join("prefixed.jsonl");
    let prefixed_text = format!(
        "\nnull\n0\nfalse\n\"\"\nnot-json\n{{\"type\":\"session\",\"version\":3,\"id\":\"ok\",\"cwd\":\"{}\"}}\n",
        cwd.display()
    );
    fs::write(&prefixed, prefixed_text).expect("write prefixed session");
    let out = cwd.join("prefixed.html");
    export_from_file(&prefixed, Some(&out), cwd)
        .expect("blank, falsy, and malformed lines before header are skipped");
    let snap = extract_session_data(&fs::read_to_string(&out).expect("read prefixed html"));
    assert_eq!(snap["header"]["id"], "ok");
}

fn invalid_header_strategy() -> impl Strategy<Value = String> {
    let prefix = prop::collection::vec(
        prop_oneof![
            Just(String::new()),
            Just("  ".to_owned()),
            Just("null".to_owned()),
            Just("0".to_owned()),
            Just("false".to_owned()),
            Just("\"\"".to_owned()),
            Just("not-json".to_owned()),
        ],
        0..4,
    );
    let non_header = prop_oneof![
        (1_u32..100).prop_map(|n| n.to_string()),
        Just("\"str\"".to_owned()),
        Just("true".to_owned()),
        Just("[1]".to_owned()),
        Just("{\"type\":\"message\",\"id\":\"m1\"}".to_owned()),
    ];
    let bad_session_id = (
        0_u32..5,
        prop_oneof![
            Just(None),
            Just(Some("42")),
            Just(Some("true")),
            Just(Some("null"))
        ],
    )
        .prop_map(|(ver, id)| {
            id.map_or_else(
                || format!("{{\"type\":\"session\",\"version\":{ver}}}"),
                |raw| format!("{{\"type\":\"session\",\"version\":{ver},\"id\":{raw}}}"),
            )
        });
    let bad_version = prop_oneof![
        Just("{\"type\":\"session\",\"id\":\"s1\",\"cwd\":\"/tmp\"}".to_owned()),
        Just("{\"type\":\"session\",\"version\":null,\"id\":\"s1\",\"cwd\":\"/tmp\"}".to_owned()),
        Just("{\"type\":\"session\",\"version\":\"3\",\"id\":\"s1\",\"cwd\":\"/tmp\"}".to_owned()),
        (0_u32..3).prop_map(|ver| format!(
            "{{\"type\":\"session\",\"version\":{ver},\"id\":\"s1\",\"cwd\":\"/tmp\"}}"
        )),
    ];
    let body = prop_oneof![
        non_header.prop_map(|first| {
            format!(
                "{first}\n{{\"type\":\"session\",\"version\":3,\"id\":\"s1\",\"cwd\":\"/tmp\"}}"
            )
        }),
        bad_session_id,
        bad_version,
    ];
    (prefix, body).prop_map(|(lines, body)| {
        if lines.is_empty() {
            format!("{body}\n")
        } else {
            format!("{}\n{body}\n", lines.join("\n"))
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn file_export_rejects_generated_invalid_headers(content in invalid_header_strategy()) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gen.jsonl");
        let out = dir.path().join("out.html");
        fs::write(&path, &content).expect("write generated");
        let err = export_from_file(&path, Some(&out), dir.path())
            .expect_err("generated invalid header must fail");
        prop_assert!(matches!(err, ExportError::InvalidSession(_)));
        prop_assert!(!out.exists());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn live_export_follows_input_symlinks_and_guards_dangling_or_nonregular() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cwd = dir.path().join("project");
    fs::create_dir_all(&cwd).expect("mkdir cwd");
    let real = dir.path().join("real.jsonl");
    let link = dir.path().join("link.jsonl");
    let link2 = dir.path().join("link2.jsonl");
    write_branched_session(&real, &cwd);
    std::os::unix::fs::symlink(&real, &link).expect("symlink real");
    std::os::unix::fs::symlink(&link, &link2).expect("symlink chain");

    let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    let store = SessionStore::new(dir.path().join("sessions"), Arc::clone(&sources));
    let manager = store
        .open(&link2, OpenOptions::default())
        .expect("open symlinked session");
    let faux = crate::provider();
    let session = crate::runtime_for(&cwd, &faux, manager, sources).await;
    let original_bytes = fs::read(&real).expect("read original after runtime open");

    let out = dir.path().join("symlink-live.html");
    let written = session
        .export_html(Some(&out))
        .await
        .expect("live export follows symlinks");
    assert_eq!(written, out);
    let snap = extract_session_data(&fs::read_to_string(&out).expect("read live html"));
    assert!(snap["systemPrompt"].is_string());
    assert!(snap["tools"].is_array());

    for alias in [&real, &link2] {
        let err = session
            .export_html(Some(alias))
            .await
            .expect_err("alias must fail");
        assert!(
            matches!(
                err,
                ExportError::OutputAliasesSource | ExportError::NonRegularOutput(_)
            ),
            "unexpected alias error for {}: {err:?}",
            alias.display()
        );
        assert_eq!(fs::read(&real).expect("real intact"), original_bytes);
    }

    fs::remove_file(&link2).expect("remove link2");
    std::os::unix::fs::symlink(dir.path().join("does-not-exist.jsonl"), &link2)
        .expect("dangling symlink");
    let dangling_out = dir.path().join("dangling.html");
    let dangling_err = session
        .export_html(Some(&dangling_out))
        .await
        .expect_err("dangling symlink must fail");
    assert!(
        matches!(dangling_err, ExportError::FileNotFound(_)),
        "expected FileNotFound for dangling symlink, got {dangling_err:?}"
    );
    assert!(!dangling_out.exists());

    fs::remove_file(&link2).expect("remove dangling link2");
    std::os::unix::fs::symlink(&cwd, &link2).expect("symlink to dir");
    let dir_out = dir.path().join("dir-sym.html");
    let dir_err = session
        .export_html(Some(&dir_out))
        .await
        .expect_err("symlink to dir must fail");
    assert!(
        matches!(dir_err, ExportError::NonRegularInput(_)),
        "expected NonRegularInput for dir symlink, got {dir_err:?}"
    );
    assert!(!dir_out.exists());

    let fifo = dir.path().join("live.fifo");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo");
    assert!(status.success(), "mkfifo failed");
    fs::remove_file(&link2).expect("remove dir link2");
    std::os::unix::fs::symlink(&fifo, &link2).expect("symlink to fifo");
    let fifo_out = dir.path().join("fifo-sym.html");
    let fifo_err = session
        .export_html(Some(&fifo_out))
        .await
        .expect_err("symlink to fifo must fail without blocking");
    assert!(
        matches!(fifo_err, ExportError::NonRegularInput(_)),
        "expected NonRegularInput for fifo symlink, got {fifo_err:?}"
    );
    assert!(!fifo_out.exists());
    session.close().await;
}

#[test]
fn file_export_handles_deep_chain_and_duplicate_id_cycle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cwd = dir.path();

    let deep_path = cwd.join("deep.jsonl");
    let mut deep_jsonl = format!(
        "{{\"type\":\"session\",\"version\":3,\"id\":\"deep-1\",\"cwd\":\"{}\"}}\n",
        cwd.display()
    );
    for i in 0_usize..12_000 {
        let parent = if i == 0 {
            "null".to_owned()
        } else {
            format!("\"e{}\"", i - 1)
        };
        writeln!(
            deep_jsonl,
            "{{\"type\":\"message\",\"id\":\"e{i}\",\"parentId\":{parent},\"timestamp\":\"2026-01-01T00:00:00.000Z\",\"message\":{{\"role\":\"user\",\"content\":\"m{i}\",\"timestamp\":1}}}}"
        )
        .expect("format deep entry");
    }
    fs::write(&deep_path, deep_jsonl).expect("write deep session");
    let deep_out = cwd.join("deep.html");
    export_from_file(&deep_path, Some(&deep_out), cwd).expect("export deep session");
    let deep_snap = extract_session_data(&fs::read_to_string(&deep_out).expect("read deep html"));
    assert_eq!(
        deep_snap["entries"].as_array().expect("entries").len(),
        12_000
    );

    let cycle_path = cwd.join("cycle.jsonl");
    let cycle_jsonl = [
        format!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"cycle-1\",\"cwd\":\"{}\"}}",
            cwd.display()
        ),
        "{\"type\":\"message\",\"id\":\"e0\",\"parentId\":null,\"timestamp\":\"2026-01-01T00:00:00.000Z\",\"message\":{\"role\":\"user\",\"content\":\"root\",\"timestamp\":1}}".to_owned(),
        "{\"type\":\"message\",\"id\":\"e1\",\"parentId\":\"e0\",\"timestamp\":\"2026-01-01T00:00:01.000Z\",\"message\":{\"role\":\"user\",\"content\":\"first\",\"timestamp\":2}}".to_owned(),
        "{\"type\":\"message\",\"id\":\"e2\",\"parentId\":\"e1\",\"timestamp\":\"2026-01-01T00:00:02.000Z\",\"message\":{\"role\":\"user\",\"content\":\"child\",\"timestamp\":3}}".to_owned(),
        "{\"type\":\"message\",\"id\":\"e1\",\"parentId\":\"e2\",\"timestamp\":\"2026-01-01T00:00:03.000Z\",\"message\":{\"role\":\"user\",\"content\":\"dup\",\"timestamp\":4}}".to_owned(),
    ]
    .join("\n")
        + "\n";
    fs::write(&cycle_path, cycle_jsonl).expect("write cycle session");
    let cycle_out = cwd.join("cycle.html");
    export_from_file(&cycle_path, Some(&cycle_out), cwd).expect("export cycle session");
    let cycle_snap =
        extract_session_data(&fs::read_to_string(&cycle_out).expect("read cycle html"));
    assert_eq!(cycle_snap["entries"].as_array().expect("entries").len(), 4);
}
