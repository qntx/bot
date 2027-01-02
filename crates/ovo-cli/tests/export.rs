//! `CLI-EXPORT`: `--export <input> [output]` CLI command and RPC `export_html`.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    reason = "subprocess integration tests"
)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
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
    serde_json::from_str(&json_text).expect("valid JSON session-data")
}

fn write_session(path: &Path, cwd: &Path) {
    let header = json!({
        "type": "session",
        "version": 3,
        "id": "cli-export-session-1",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "cwd": cwd.to_string_lossy(),
    });
    let user = json!({
        "type": "message",
        "id": "u1",
        "parentId": null,
        "timestamp": "2026-01-01T00:00:01.000Z",
        "message": {
            "role": "user",
            "content": "export me",
            "timestamp": 1_767_225_601_000_i64,
        }
    });
    fs::write(path, format!("{header}\n{user}\n")).expect("write session");
}

fn faux_script() -> String {
    json!({
        "models": [{"id": "faux-1"}],
        "responses": [{
            "role": "assistant",
            "content": [{"type": "text", "text": "hello"}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "stop", "timestamp": 1_767_323_045_678_i64,
        }],
    })
    .to_string()
}

fn ovo_cmd(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ovo"));
    cmd.current_dir(root.join("work"))
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("OVO_CODING_AGENT_DIR", root.join("agent"))
        .env("OVO_OFFLINE", "1");
    cmd
}

fn assert_cli_exports(root: &Path, session: &Path) {
    let default_out = ovo_cmd(root)
        .args(["--export", session.to_str().expect("utf8")])
        .output()
        .expect("run --export default");
    assert_eq!(
        default_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&default_out.stderr)
    );
    let expected_default = root.join("work/ovo-session-sample.html");
    let stdout_default = String::from_utf8_lossy(&default_out.stdout);
    assert_eq!(
        stdout_default.matches("Exported to: ").count(),
        1,
        "must print Exported to once: {stdout_default}"
    );
    assert_eq!(
        stdout_default.trim(),
        format!("Exported to: {}", expected_default.display()),
        "default export path printed"
    );
    let snap = extract_session_data(&fs::read_to_string(&expected_default).expect("read html"));
    assert_eq!(
        snap["header"]["id"], "cli-export-session-1",
        "exported header id"
    );
    assert!(
        snap.get("systemPrompt").is_none(),
        "file export omits systemPrompt"
    );
    assert!(snap.get("tools").is_none(), "file export omits tools");

    let explicit_path = root.join("work/custom.html");
    let explicit_out = ovo_cmd(root)
        .args([
            "--export",
            session.to_str().expect("utf8"),
            explicit_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export explicit");
    assert_eq!(
        explicit_out.status.code(),
        Some(0),
        "explicit export exits 0"
    );
    assert_eq!(
        String::from_utf8_lossy(&explicit_out.stdout).trim(),
        format!("Exported to: {}", explicit_path.display()),
        "explicit export path printed"
    );
    assert!(explicit_path.exists(), "explicit export file exists");
}

fn assert_cli_failures(root: &Path, session: &Path, original_bytes: &[u8]) {
    let missing_in = root.join("work/missing.jsonl");
    let missing_target = root.join("work/missing-out.html");
    let missing_out = ovo_cmd(root)
        .args([
            "--export",
            missing_in.to_str().expect("utf8"),
            missing_target.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export missing");
    assert_eq!(missing_out.status.code(), Some(1), "missing input exits 1");
    assert!(!missing_target.exists(), "missing input creates no target");
    assert!(
        String::from_utf8_lossy(&missing_out.stderr).contains("File not found:"),
        "missing input reports File not found"
    );

    let alias_out = ovo_cmd(root)
        .args([
            "--export",
            session.to_str().expect("utf8"),
            session.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export alias");
    assert_eq!(alias_out.status.code(), Some(1), "alias export exits 1");
    assert!(
        String::from_utf8_lossy(&alias_out.stderr).contains("Output aliases session file"),
        "alias export reports alias error"
    );
    assert_eq!(
        fs::read(session).expect("source intact"),
        original_bytes,
        "alias leaves source untouched"
    );

    let hardlink = root.join("work/sample-hl.html");
    fs::hard_link(session, &hardlink).expect("hardlink");
    let hl_out = ovo_cmd(root)
        .args([
            "--export",
            session.to_str().expect("utf8"),
            hardlink.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export hardlink");
    assert_eq!(hl_out.status.code(), Some(1), "hardlink alias exits 1");
    assert_eq!(
        fs::read(session).expect("source intact"),
        original_bytes,
        "hardlink leaves source untouched"
    );

    let dir_out = ovo_cmd(root)
        .args([
            "--export",
            root.join("work").to_str().expect("utf8"),
            root.join("work/dir-out.html").to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export dir input");
    assert_eq!(dir_out.status.code(), Some(1), "dir input exits 1");
    assert!(
        !root.join("work/dir-out.html").exists(),
        "dir input creates no target"
    );

    assert_unix_cli_failures(root, session, &missing_in, original_bytes);
}

#[cfg(unix)]
fn assert_unix_cli_failures(root: &Path, session: &Path, missing_in: &Path, original_bytes: &[u8]) {
    let fifo = root.join("work/in.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo")
            .success(),
        "mkfifo succeeds"
    );
    let fifo_out = ovo_cmd(root)
        .args([
            "--export",
            fifo.to_str().expect("utf8"),
            root.join("work/fifo-out.html").to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export fifo");
    assert_eq!(fifo_out.status.code(), Some(1), "FIFO input exits 1");
    assert!(
        !root.join("work/fifo-out.html").exists(),
        "FIFO input creates no target"
    );

    let symlink = root.join("work/sample-link.html");
    std::os::unix::fs::symlink(session, &symlink).expect("symlink");
    let sym_out = ovo_cmd(root)
        .args([
            "--export",
            session.to_str().expect("utf8"),
            symlink.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export symlink");
    assert_eq!(sym_out.status.code(), Some(1), "symlink output exits 1");
    assert_eq!(
        fs::read(session).expect("source intact"),
        original_bytes,
        "symlink leaves source untouched"
    );

    let target = root.join("work/keep.html");
    fs::write(&target, b"keep").expect("seed");
    fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).expect("chmod");
    let preserve_out = ovo_cmd(root)
        .args([
            "--export",
            missing_in.to_str().expect("utf8"),
            target.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export preserve");
    assert_eq!(
        preserve_out.status.code(),
        Some(1),
        "missing preserve exits 1"
    );
    assert_eq!(
        fs::read(&target).expect("preserved bytes"),
        b"keep",
        "existing target bytes preserved"
    );
    assert_eq!(
        fs::metadata(&target).expect("meta").permissions().mode() & 0o777,
        0o644,
        "existing target mode preserved"
    );
}

#[cfg(not(unix))]
fn assert_unix_cli_failures(
    _root: &Path,
    _session: &Path,
    _missing_in: &Path,
    _original_bytes: &[u8],
) {
}

fn run_rpc_commands(
    root: &Path,
    script_path: &Path,
    extra_args: &[&str],
    commands: &[Value],
) -> Vec<Value> {
    let mut args = vec!["--mode", "rpc", "--provider", "faux", "--model", "faux-1"];
    args.extend_from_slice(extra_args);
    let mut child = ovo_cmd(root)
        .args(args)
        .env("OVO_TEST_FAUX_SCRIPT", script_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ovo rpc");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        for cmd in commands {
            writeln!(stdin, "{cmd}").expect("write rpc command");
        }
        stdin.flush().expect("flush");
    }
    let replies = BufReader::new(child.stdout.take().expect("stdout"))
        .lines()
        .map(|line| serde_json::from_str(&line.expect("line")).expect("json"))
        .collect();
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut stderr)
        .expect("read rpc stderr");
    assert_eq!(
        child.wait().expect("wait rpc").code(),
        Some(0),
        "rpc child exits 0 (stderr: {stderr})"
    );
    replies
}

fn assert_rpc_exports(root: &Path, session: &Path) {
    let script_path = root.join("faux.json");
    fs::write(&script_path, faux_script()).expect("write faux script");
    let rpc_out_path = root.join("work/rpc-exported.html");
    let replies = run_rpc_commands(
        root,
        &script_path,
        &["--session", session.to_str().expect("utf8")],
        &[
            json!({"id": "e1", "type": "export_html", "outputPath": rpc_out_path}),
            json!({"id": "e2", "type": "export_html", "outputPath": session}),
        ],
    );
    let e1 = replies
        .iter()
        .find(|v| v["id"] == "e1")
        .expect("e1 response");
    assert_eq!(e1["success"], true, "{e1}");
    assert_eq!(e1["command"], "export_html", "e1 command name");
    assert_eq!(
        e1["data"]["path"],
        rpc_out_path.to_string_lossy().as_ref(),
        "e1 returned path"
    );
    let rpc_snap = extract_session_data(&fs::read_to_string(&rpc_out_path).expect("read rpc html"));
    assert!(
        rpc_snap["systemPrompt"].is_string(),
        "live rpc export includes systemPrompt"
    );
    assert!(
        rpc_snap["tools"].is_array(),
        "live rpc export includes tools"
    );
    let e2 = replies
        .iter()
        .find(|v| v["id"] == "e2")
        .expect("e2 response");
    assert_eq!(e2["success"], false, "{e2}");
    assert_eq!(
        e2["error"], "Output aliases session file",
        "e2 alias error message"
    );

    let mem_target = root.join("work/mem.html");
    let mem_replies = run_rpc_commands(
        root,
        &script_path,
        &["--no-session"],
        &[json!({"id": "m1", "type": "export_html", "outputPath": mem_target})],
    );
    let m1 = mem_replies
        .iter()
        .find(|v| v["id"] == "m1")
        .expect("m1 response");
    assert_eq!(m1["success"], false, "{m1}");
    assert_eq!(
        m1["error"], "Cannot export in-memory session to HTML",
        "m1 in-memory error message"
    );
    assert!(!mem_target.exists(), "in-memory export creates no file");
}

/// parity: CLI-EXPORT
#[test]
fn export_paths_and_rpc() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root_buf = fs::canonicalize(temp.path()).expect("canonical root");
    let root = root_buf.as_path();
    for dir in ["work", "home", "tmp", "agent"] {
        fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    let session = root.join("work/sample.jsonl");
    write_session(&session, &root.join("work"));
    let original_bytes = fs::read(&session).expect("original bytes");

    assert_cli_exports(root, &session);
    assert_cli_failures(root, &session, &original_bytes);
    assert_rpc_exports(root, &session);
}

#[test]
fn export_cli_rejects_invalid_headers() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root_buf = fs::canonicalize(temp.path()).expect("canonical root");
    let root = root_buf.as_path();
    for dir in ["work", "home", "tmp", "agent"] {
        fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    let bad = root.join("work/bad.jsonl");
    let out = root.join("work/out.html");
    fs::write(&bad, "{\"type\":\"session\",\"version\":1}\n").expect("write bad");
    let bad_res = ovo_cmd(root)
        .args([
            "--export",
            bad.to_str().expect("utf8"),
            out.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export bad");
    assert_eq!(bad_res.status.code(), Some(1), "bad header exits 1");
    assert!(
        String::from_utf8_lossy(&bad_res.stderr)
            .contains("Session file is not a valid ovo session:"),
        "stderr: {}",
        String::from_utf8_lossy(&bad_res.stderr)
    );
    assert!(!out.exists(), "bad header creates no output file");

    let nonfirst = root.join("work/nonfirst.jsonl");
    let out2 = root.join("work/out2.html");
    fs::write(
        &nonfirst,
        "5\n{\"type\":\"session\",\"version\":3,\"id\":\"s1\",\"cwd\":\"/tmp\"}\n",
    )
    .expect("write nonfirst");
    let nonfirst_res = ovo_cmd(root)
        .args([
            "--export",
            nonfirst.to_str().expect("utf8"),
            out2.to_str().expect("utf8"),
        ])
        .output()
        .expect("run --export nonfirst");
    assert_eq!(
        nonfirst_res.status.code(),
        Some(1),
        "nonfirst header exits 1"
    );
    assert!(
        String::from_utf8_lossy(&nonfirst_res.stderr)
            .contains("Session file is not a valid ovo session:"),
        "stderr: {}",
        String::from_utf8_lossy(&nonfirst_res.stderr)
    );
    assert!(!out2.exists(), "nonfirst header creates no output file");
}

#[cfg(unix)]
#[test]
fn rpc_export_follows_symlinked_session() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root_buf = fs::canonicalize(temp.path()).expect("canonical root");
    let root = root_buf.as_path();
    for dir in ["work", "home", "tmp", "agent"] {
        fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    let real = root.join("work/real.jsonl");
    let link = root.join("work/link.jsonl");
    write_session(&real, &root.join("work"));
    let original_bytes = fs::read(&real).expect("original bytes");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");

    let script_path = root.join("faux.json");
    fs::write(&script_path, faux_script()).expect("write faux script");
    let out_path = root.join("work/sym-rpc.html");
    let replies = run_rpc_commands(
        root,
        &script_path,
        &["--session", link.to_str().expect("utf8")],
        &[
            json!({"id": "s1", "type": "export_html", "outputPath": out_path}),
            json!({"id": "s2", "type": "export_html", "outputPath": real}),
        ],
    );
    let s1 = replies
        .iter()
        .find(|v| v["id"] == "s1")
        .expect("s1 response");
    assert_eq!(s1["success"], true, "{s1}");
    assert_eq!(s1["data"]["path"], out_path.to_string_lossy().as_ref());
    let snap = extract_session_data(&fs::read_to_string(&out_path).expect("read html"));
    assert!(snap["systemPrompt"].is_string());
    assert!(snap["tools"].is_array());

    let s2 = replies
        .iter()
        .find(|v| v["id"] == "s2")
        .expect("s2 response");
    assert_eq!(s2["success"], false, "{s2}");
    assert_eq!(s2["error"], "Output aliases session file");
    let after = fs::read(&real).expect("real intact");
    assert!(
        after.starts_with(&original_bytes),
        "alias export must preserve original session prefix"
    );
    let after_text = String::from_utf8(after).expect("utf8 session jsonl");
    assert!(
        !after_text.contains("<!doctype html>"),
        "alias export must not overwrite session with HTML"
    );
}
