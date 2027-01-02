//! Live Node interop driving compiled `ovo --mode rpc` with both pinned pi
//! `RpcClient` and `@qntx/ovo` `OvoRpcClient`.
#![cfg(unix)]
#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    clippy::tests_outside_test_module,
    reason = "live interop test orchestrates Node and compiled ovo subprocesses"
)]

use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::Duration;

use serde_json::Value;
use tokio::process::Command;

const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(120);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn pinned_node_version(root: &Path) -> String {
    let raw = std::fs::read_to_string(root.join(".node-version")).expect("read .node-version");
    format!("v{}", raw.trim().trim_start_matches('v'))
}

// Pi merges process.env into its child settings. Isolate the driver itself so
// neither client can discover the parent's providers or configuration.
fn isolated_command(program: &str, work_root: &Path) -> StdCommand {
    let mut command = StdCommand::new(program);
    command
        .env_clear()
        .env("PATH", std::env::var_os("PATH").expect("PATH"))
        .env("HOME", work_root)
        .env("TMPDIR", work_root)
        .env("OVO_OFFLINE", "1")
        .current_dir(work_root);
    command
}

fn require_node(root: &Path, work_root: &Path) -> bool {
    let required = std::env::var_os("OVO_REQUIRE_NODE").is_some();
    let expected = pinned_node_version(root);
    let version = isolated_command("node", work_root)
        .arg("--version")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned());
    let has_pi = root
        .join("node_modules/@earendil-works/pi-coding-agent/package.json")
        .exists();
    if has_pi && version.as_deref() == Some(expected.as_str()) {
        return true;
    }
    assert!(
        !required,
        "live RPC interop requires node {expected} and @earendil-works/pi-coding-agent \
         (found node={version:?}, has_pi={has_pi})"
    );
    println!(
        "skipping live RPC interop: node={version:?} (want {expected}), has_pi={has_pi} \
         (set OVO_REQUIRE_NODE=1 to enforce)"
    );
    false
}

async fn run_driver_async(root: &Path, mode: &str, work_root: &Path) -> Value {
    let child = Command::from(isolated_command("node", work_root))
        .arg(root.join("scripts/parity/rpc-interop-driver.ts"))
        .arg(mode)
        .arg(env!("CARGO_BIN_EXE_ovo"))
        .arg(work_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .expect("spawn rpc-interop-driver");
    let pid = child.id();
    let output = tokio::time::timeout(WATCHDOG_TIMEOUT, child.wait_with_output()).await;
    let Ok(output) = output else {
        if let Some(pgid) = pid {
            drop(
                Command::new("kill")
                    .args(["-KILL", &format!("-{pgid}")])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .await,
            );
        }
        panic!("rpc-interop-driver ({mode}) exceeded {WATCHDOG_TIMEOUT:?} watchdog");
    };
    let output = output.expect("wait rpc-interop-driver");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "rpc-interop-driver ({mode}) failed ({:?})\nstdout: {stdout}\nstderr: {stderr}",
        output.status.code()
    );
    let line = stdout
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_else(|| panic!("driver ({mode}) produced no JSON line\nstderr: {stderr}"));
    serde_json::from_str(line)
        .unwrap_or_else(|error| panic!("driver ({mode}) invalid JSON {line}: {error}"))
}

fn run_driver(root: &Path, mode: &str, work_root: &Path) -> Value {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime")
        .block_on(run_driver_async(root, mode, work_root))
}

/// parity: RPC-INTEROP
#[test]
fn both_clients_drive_ovo() {
    let root = repo_root();
    let temp = tempfile::tempdir().expect("tempdir");
    let work_root = temp.path().canonicalize().expect("canonicalize");
    if !require_node(&root, &work_root) {
        return;
    }
    let summary = run_driver(&root, "rpc-all", &work_root);
    assert_eq!(summary["ok"], true, "{summary}");
    assert_eq!(summary["commandCount"], 33, "{summary}");
    assert_eq!(summary["rawWireChecked"], true, "{summary}");
    assert_eq!(summary["launchFailureChecked"], true, "{summary}");
    assert_eq!(summary["survivingPids"], 0, "{summary}");
    assert_eq!(summary["pi"], summary["ovo"], "pi vs OvoRpcClient mismatch");
    drop(temp);
    assert!(!work_root.exists(), "temp workspace must be scrubbed");
}

fn assert_session_failure_cases(
    store: &ovo_session::SessionStore,
    work_root: &Path,
    forked: &mut ovo_session::SessionManager,
) {
    // Failure case 1: unsupported v1 header is rejected without mutating bytes.
    let v1_path = work_root.join("v1.jsonl");
    let v1_bytes = format!(
        "{}\n",
        serde_json::json!({
            "type": "session",
            "version": 1,
            "id": "legacy-v1",
            "timestamp": "2026-01-01T00:00:00.000Z",
            "cwd": work_root,
        })
    );
    std::fs::write(&v1_path, &v1_bytes).expect("write v1");
    let v1_err = store
        .open(&v1_path, ovo_session::OpenOptions::default())
        .expect_err("v1 must be rejected");
    assert!(
        matches!(v1_err, ovo_session::OpenError::UnsupportedVersion { .. }),
        "unexpected error: {v1_err}"
    );
    let rpc_v1 = isolated_command(env!("CARGO_BIN_EXE_ovo"), work_root)
        .args(["--mode", "rpc", "--session"])
        .arg(&v1_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn ovo v1");
    assert!(!rpc_v1.status.success(), "ovo must reject v1 session");
    assert_eq!(
        std::fs::read_to_string(&v1_path).expect("read v1"),
        v1_bytes,
        "v1 session bytes untouched"
    );

    // Failure case 2: unknown parent/fork entry ID leaves session unchanged.
    assert!(
        matches!(
            forked.branch("no-such-id"),
            Err(ovo_session::BranchError::EntryNotFound(_))
        ),
        "unknown branch target must fail"
    );

    // Failure case 3: corrupt UTF-8 and corrupt JSONL reject load without mutating bytes.
    for (name, bytes) in [
        ("bad-utf8.jsonl", b"\xff\xfe\n".as_slice()),
        ("bad-json.jsonl", b"{not-json\n".as_slice()),
    ] {
        let path = work_root.join(name);
        std::fs::write(&path, bytes).expect("write corrupt file");
        let err = store
            .open(&path, ovo_session::OpenOptions::default())
            .expect_err("corrupt file must be rejected");
        assert!(
            matches!(err, ovo_session::OpenError::NotASession { .. }),
            "{name}: unexpected error: {err}"
        );
        assert_eq!(std::fs::read(&path).expect("read corrupt"), bytes, "{name}");
    }
    assert!(
        ovo_session::session_header_id(&work_root.join("bad-utf8.jsonl")).is_err(),
        "invalid UTF-8 must fail session_header_id"
    );
}

/// parity: SESSION-INTEROP
#[test]
fn rpc_sessions_round_trip() {
    let root = repo_root();
    let temp = tempfile::tempdir().expect("tempdir");
    let work_root = temp.path().canonicalize().expect("canonicalize");
    if !require_node(&root, &work_root) {
        return;
    }
    let summary = run_driver(&root, "session-round-trip", &work_root);
    assert_eq!(summary["ok"], true, "{summary}");
    assert_eq!(summary["survivingPids"], 0, "{summary}");

    let resumed_path = PathBuf::from(summary["resumedFile"].as_str().expect("resumedFile"));
    let forked_path = PathBuf::from(summary["forkedFile"].as_str().expect("forkedFile"));
    let store = ovo_session::SessionStore::new(
        work_root.join("session-rt/agent"),
        std::sync::Arc::new(ovo_session::SystemSources),
    );
    let resumed = store
        .open(&resumed_path, ovo_session::OpenOptions::default())
        .expect("open resumed session");
    let resumed_session = resumed.session();
    assert_eq!(resumed_session.leaf_id(), summary["resumedLeafId"].as_str());
    assert_eq!(
        serde_json::json!(resumed_session.entry_count()),
        summary["resumedEntryCount"]
    );
    let branch_ids: Vec<&str> = resumed_session
        .branch_path(None)
        .into_iter()
        .filter_map(ovo_session::Entry::id)
        .collect();
    assert_eq!(serde_json::json!(branch_ids), summary["resumedBranch"]);
    for (id, label) in summary["resumedLabels"].as_object().expect("resumedLabels") {
        assert_eq!(resumed_session.label(id), label.as_str(), "label {id}");
    }
    let context = resumed_session.build_session_context();
    let ctx_roles: Vec<&str> = context
        .messages
        .iter()
        .filter_map(|message| message.as_map().get("role").and_then(Value::as_str))
        .collect();
    assert_eq!(serde_json::json!(ctx_roles), summary["resumedContextRoles"]);

    let mut forked = store
        .open(&forked_path, ovo_session::OpenOptions::default())
        .expect("open forked session");
    let forked_session = forked.session();
    assert_eq!(
        forked_session.header().parent_session(),
        summary["forkedParentSession"].as_str()
    );
    assert_eq!(forked_session.leaf_id(), summary["forkedLeafId"].as_str());
    assert_eq!(
        serde_json::json!(forked_session.entry_count()),
        summary["forkedEntryCount"]
    );

    assert_session_failure_cases(&store, &work_root, &mut forked);
    assert_eq!(
        resumed_session.leaf_id(),
        summary["resumedLeafId"].as_str(),
        "resumed leaf untouched"
    );
}

/// parity: RPC-EXT-UI
#[test]
fn extension_ui_interop() {
    let root = repo_root();
    let temp = tempfile::tempdir().expect("tempdir");
    let work_root = temp.path().canonicalize().expect("canonicalize");
    if !require_node(&root, &work_root) {
        return;
    }
    let summary = run_driver(&root, "extension-ui", &work_root);
    assert_eq!(summary["ok"], true, "{summary}");
    assert_eq!(summary["survivingPids"], 0, "{summary}");

    let methods: std::collections::HashSet<&str> = summary["methodsSeen"]
        .as_array()
        .expect("methodsSeen")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for required in [
        "select",
        "confirm",
        "input",
        "editor",
        "notify",
        "setStatus",
        "setWidget",
        "setTitle",
        "set_editor_text",
    ] {
        assert!(
            methods.contains(required),
            "missing method {required}: {summary}"
        );
    }
    assert_eq!(
        summary["uniqueIdCount"].as_u64(),
        summary["methodsSeen"]
            .as_array()
            .map(|items| items.len() as u64),
        "every extension UI request must carry a unique id"
    );

    let records = summary["records"].as_array().expect("records");
    assert!(
        records
            .iter()
            .any(|r| r["event"] == "project_trust" && r["confirmed"] == true),
        "missing trust confirmation: {summary}"
    );
    assert!(
        records.iter().any(|r| {
            r["event"] == "ui_flow"
                && r["selected"] == "two"
                && r["input"] == "typed"
                && r["edited"] == "edited"
                && r["cancelled"].is_null()
        }),
        "unexpected ui_flow record: {summary}"
    );
    assert!(
        records.iter().any(|r| {
            r["event"] == "replace_dialogs"
                && r["first"] == "rev-r0-first"
                && r["second"] == "rev-r0-second"
        }),
        "unexpected replace_dialogs record: {summary}"
    );
}
