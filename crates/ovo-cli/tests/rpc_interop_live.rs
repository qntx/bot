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

fn require_node(root: &Path) -> bool {
    let required = std::env::var_os("OVO_REQUIRE_NODE").is_some();
    let expected = pinned_node_version(root);
    let version = StdCommand::new("node")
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
    if required {
        panic!(
            "live RPC interop requires node {expected} and @earendil-works/pi-coding-agent \
             (found node={version:?}, has_pi={has_pi})"
        );
    }
    println!(
        "skipping live RPC interop: node={version:?} (want {expected}), has_pi={has_pi} \
         (set OVO_REQUIRE_NODE=1 to enforce)"
    );
    false
}

async fn run_driver_async(root: &Path, mode: &str, work_root: &Path) -> Value {
    let child = Command::new("node")
        .arg("scripts/parity/rpc-interop-driver.ts")
        .arg(mode)
        .arg(env!("CARGO_BIN_EXE_ovo"))
        .arg(work_root)
        .current_dir(root)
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
    if !require_node(&root) {
        return;
    }
    let temp = tempfile::tempdir().expect("tempdir");
    let work_root = temp.path().canonicalize().expect("canonicalize");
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
