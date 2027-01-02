//! Design §6.2 — rejected flags, session selection, signals with child trees,
//! hygiene, and the pi→ovo interop direction.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::shadow_unrelated,
    clippy::disallowed_methods,
    clippy::panic,
    clippy::items_after_statements,
    clippy::excessive_nesting,
    clippy::cast_possible_truncation,
    reason = "subprocess integration tests"
)]

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use common::padded_root;

fn script(text: &str) -> String {
    let message = |text: &str| {
        serde_json::json!({
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "stop", "timestamp": 1_767_323_045_678_i64,
        })
    };
    serde_json::json!({
        "models": [{"id":"faux-1"},{"id":"faux-think","reasoning":true}],
        "responses": [message(text)],
    })
    .to_string()
}

struct Root {
    // Held for its drop; the padded root inside it is what tests use.
    _temp: tempfile::TempDir,
    root: PathBuf,
}

impl Root {
    fn new() -> Self {
        let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
        let temp = tempfile::Builder::new()
            .prefix("ovo-cli-test-")
            .tempdir_in(temp_root)
            .expect("tempdir");
        let root = padded_root(temp.path());
        for dir in ["work", "home", "tmp", "agent"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        Self { _temp: temp, root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write_script(&self, content: &str) -> PathBuf {
        let path = self.path().join("script.json");
        std::fs::write(&path, content).expect("script");
        path
    }

    fn command(&self, argv: &[&str]) -> Command {
        self.command_at(argv, 1_767_323_045_678)
    }

    fn command_at(&self, argv: &[&str], clock_ms: i64) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
        command
            .args(argv)
            .current_dir(self.path().join("work"))
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", self.path().join("home"))
            .env("TMPDIR", self.path().join("tmp"))
            .env("TZ", "UTC")
            .env("OVO_CODING_AGENT_DIR", self.path().join("agent"))
            .env("OVO_PACKAGE_DIR", "/pi-package")
            .env("OVO_TEST_CLOCK_MS", clock_ms.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(
        &self,
        argv: &[&str],
        script_content: Option<&str>,
        stdin: impl AsRef<[u8]>,
    ) -> (String, String, i32) {
        let mut command = self.command(argv);
        if let Some(content) = script_content {
            command
                .env("OVO_TEST_FAUX_SCRIPT", self.write_script(content))
                .env("OVO_TEST_FAUX_LOG", self.path().join("requests.jsonl"));
        }
        let mut child = command.spawn().expect("spawn");
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(stdin.as_ref())
            .expect("stdin write");
        let output = child.wait_with_output().expect("wait");
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.code().unwrap_or(-1),
        )
    }

    fn run_at(
        &self,
        argv: &[&str],
        script_content: &str,
        stdin_text: &str,
        clock_ms: i64,
    ) -> (String, String, i32) {
        let script = self.write_script(script_content);
        let log = self.path().join("requests.jsonl");
        let mut command = self.command_at(argv, clock_ms);
        command
            .env("OVO_TEST_FAUX_SCRIPT", &script)
            .env("OVO_TEST_FAUX_LOG", &log);
        let mut child = command.spawn().expect("spawn");
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(stdin_text.as_bytes())
            .expect("stdin write");
        let output = child.wait_with_output().expect("wait");
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.code().unwrap_or(-1),
        )
    }

    fn session_files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        collect(self.path().join("agent").as_path(), &mut out);
        out
    }
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(read) = std::fs::read_dir(dir) {
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect(&path, out);
            } else if path.extension().is_some_and(|e| e == "jsonl") {
                out.push(path);
            }
        }
    }
}

/// `padded_root` reproduces upstream's exactly-128-**UTF-16-unit** scenario
/// root (`String.prototype.length` in generate-harness.ts): faux token usage
/// counts prompt characters by UTF-16 units, so a root padded by bytes is
/// too short once the tempdir path holds non-ASCII.
#[test]
fn padded_root_uses_js_units() {
    for marker in ["ascii", "\u{6771}\u{4eac}", "\u{1f408}"] {
        let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
        let temp = tempfile::Builder::new()
            .prefix(&format!("ovo-pad-{marker}-"))
            .tempdir_in(temp_root)
            .expect("tempdir");
        let root = padded_root(temp.path());
        assert_eq!(
            ovo_ai::text::js_len(&root.to_string_lossy()),
            128,
            "{marker}: the scenario root is exactly 128 UTF-16 code units"
        );
    }
}

#[test]
fn invalid_stdin_stops_before_session() {
    let root = Root::new();
    let faux = script("unexpected");
    for args in [
        &["--model", "faux/faux-1", "-p", "prompt"][..],
        &["--mode", "json", "prompt", "@missing"],
    ] {
        for bytes in [&b"\xff"[..], b"prefix\xffsuffix", b"incomplete\xc2"] {
            let (stdout, stderr, code) = root.run(args, Some(&faux), bytes);
            assert!(!root.path().join("requests.jsonl").exists(), "sent prompt");
            assert!(root.session_files().is_empty(), "created a session");
            assert_eq!(code, 1);
            assert_eq!(stdout, "");
            assert!(
                stderr.starts_with("Error: Could not read stdin"),
                "{stderr}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn undecodable_arguments_never_echo_bytes() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    let root = Root::new();
    let marker = format!("check-{}", std::process::id());
    for args in [
        &["-p", "q"][..],
        &["sessions", "delete"],
        &["sessions", "list"],
        &["import-pi"],
    ] {
        for (prefix, error) in [
            ("--api-key=", "Unknown option: --api-key"),
            ("", "Argument is not valid UTF-8"),
        ] {
            let mut raw = format!("{prefix}{marker}=").into_bytes();
            raw.push(0xff);
            let output = root
                .command(args)
                .arg(OsStr::from_bytes(&raw))
                .env(
                    "OVO_TEST_FAUX_SCRIPT",
                    root.write_script(&script("unexpected")),
                )
                .env("OVO_TEST_FAUX_LOG", root.path().join("requests.jsonl"))
                .output()
                .expect("run");
            assert!(
                !String::from_utf8_lossy(&output.stderr).contains(&marker),
                "argument leaked"
            );
            assert_eq!(output.status.code(), Some(1));
            assert_eq!(output.stdout.len(), 0);
            assert_eq!(
                String::from_utf8_lossy(&output.stderr),
                format!("Error: {error}\n")
            );
            assert_eq!(root.session_files().len(), 0);
            assert!(!root.path().join("requests.jsonl").exists());
        }
    }
}

#[test]
fn invalid_key_option_omits_value() {
    let root = Root::new();
    let marker = format!("marker-{}", std::process::id());
    let faux = script("unexpected");
    let check = |prefix: &[&str], token: &str, expected: &str| {
        let mut argv = prefix.to_vec();
        argv.push(token);
        let (stdout, stderr, code) = root.run(&argv, Some(&faux), "");
        assert_eq!(code, 1);
        assert!(
            !stdout.contains(&marker) && !stderr.contains(&marker),
            "marker leaked for {prefix:?}"
        );
        assert_eq!(stdout, "");
        let label = if prefix[0] == "-p" { "Error: " } else { "" };
        assert_eq!(stderr, format!("{label}Unknown option: {expected}\n"));
        assert!(root.session_files().is_empty(), "unexpected session");
        assert!(!root.path().join("requests.jsonl").exists());
    };
    let token = format!("--api-key={marker}=tail==");
    for prefix in [
        &["-p", "q", "--model", "faux/faux-1"][..],
        &["sessions", "list"],
        &["sessions", "delete"],
        &["import-pi"],
    ] {
        check(prefix, &format!("--api-key={marker}"), "--api-key");
        check(prefix, &token, "--api-key");
        check(prefix, "--model=test", "--model=test");
    }
    for prefix in [
        &["-p", "q", "--thinking"][..],
        &["-p", "q", "--agent-dir"],
        &["sessions", "list", "--session-dir"],
        &["sessions", "delete", "id", "--session-dir"],
    ] {
        check(prefix, &token, "--api-key");
    }
}

#[test]
fn rejected_upstream_flags_name_the_flag() {
    for (argv, token) in [
        (vec!["--session-id", "abc", "-p", "q"], "--session-id"),
        (vec!["-ne", "-p", "q"], "-ne"),
        (vec!["-r"], "-r"),
        (vec!["--bogus"], "--bogus"),
        (vec!["install", "x"], "install"),
    ] {
        let root = Root::new();
        let (stdout, stderr, code) = root.run(&argv, None, "");
        assert_eq!(code, 1, "{argv:?}");
        assert!(stderr.contains(token), "{argv:?}: {stderr}");
        assert!(stderr.contains("Error: "), "{argv:?}: {stderr}");
        assert_eq!(stdout, "", "{argv:?}");
        assert!(root.session_files().is_empty(), "{argv:?} wrote a session");
    }
    let root = Root::new();
    let (_o, stderr, _c) = root.run(&["-r"], None, "");
    assert!(stderr.contains("use --session <path|id>"), "{stderr}");
}

#[test]
fn list_models_probes_command_keys_without_running_them() {
    let root = Root::new();
    let marker = root.path().join("command-ran");
    let models_json = serde_json::json!({
        "providers": {"faux": {"apiKey": format!("!touch {}", marker.display())}}
    });
    std::fs::write(
        root.path().join("agent").join("models.json"),
        models_json.to_string(),
    )
    .expect("models.json");
    let (stdout, _stderr, code) = root.run(&["--list-models"], Some(&script("ok")), "");
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("faux-1"), "{stdout}");
    assert!(
        !marker.exists(),
        "the auth check must not execute the !command"
    );
}

#[test]
fn list_models_missing_env_key_is_unavailable() {
    let root = Root::new();
    let models_json = serde_json::json!({
        "providers": {"faux": {"apiKey": "$OVO_DEFINITELY_MISSING_VAR"}}
    });
    std::fs::write(
        root.path().join("agent").join("models.json"),
        models_json.to_string(),
    )
    .expect("models.json");
    let (stdout, _stderr, _code) = root.run(&["--list-models"], Some(&script("ok")), "");
    assert!(
        !stdout.contains("faux-1"),
        "an unset $VAR reads as unconfigured: {stdout}"
    );
}

#[test]
fn list_models_keeps_nel_inside_token() {
    let root = Root::new();
    let faux = script("ok");
    let (stdout, stderr, code) = root.run(&["--list-models", "faux\u{0085}1"], Some(&faux), "");
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stderr, "");
    assert_eq!(stdout, "No models matching \"faux\u{0085}1\"\n");

    let (stdout, stderr, code) =
        root.run(&["--list-models", "\u{feff}faux\u{feff}1"], Some(&faux), "");
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stderr, "");
    assert!(stdout.contains("faux-1"), "{stdout}");
    assert!(!stdout.contains("faux-think"), "{stdout}");
}

#[test]
fn rpc_rejects_files_before_expansion_but_metadata_wins() {
    let root = Root::new();
    let (stdout, stderr, code) = root.run(&["--mode", "rpc", "@missing"], None, "");
    assert_eq!(code, 1);
    assert_eq!(
        stderr,
        "Error: @file arguments are not supported in RPC mode\n"
    );
    assert_eq!(stdout, "");
    assert!(root.session_files().is_empty(), "rpc wrote a session");
    for flag in ["--help", "--version"] {
        let (out, err, status) = root.run(&["--mode", "rpc", flag, "@missing"], None, "");
        assert_eq!(status, 0, "{err}");
        assert_ne!(out, "");
    }
}

#[test]
fn rpc_state_is_local_and_bad_records_do_not_stop_dispatch() {
    let root = Root::new();
    std::fs::write(
        root.path().join("agent/settings.json"),
        r#"{"compaction":{"enabled":false},"steeringMode":"all"}"#,
    )
    .expect("settings");
    let args = [
        "--mode",
        "rpc",
        "--model",
        "faux/faux-1",
        "--no-session",
        "-p",
        "ignored",
    ];
    let (out, err, status) = root.run(
        &args,
        Some(&script("unused")),
        concat!(
            "\n{\nnull\n[]\n{}\n{\"type\":0}\n{\"type\":\"get_state\",\"id\":null}\n",
            "{\"type\":\"extension_ui_response\"}\n{\"id\":\"a\",\"type\":\"other\"}\r\n",
            "{\"id\":\"🐈\u{2028}\u{2029}\",\"type\":\"get_state\"}",
        ),
    );
    assert_eq!(status, 0, "{err}");
    assert!(out.ends_with('\n'));
    let rows: Vec<serde_json::Value> = out
        .split_terminator('\n')
        .map(|line| serde_json::from_str(line).expect("response"))
        .collect();
    assert_eq!(rows.len(), 9);
    let mut invalid = 0;
    let mut syntax = 0;
    for row in rows.iter().filter(|row| row["command"] == "parse") {
        let error = row["error"].as_str().expect("error");
        assert!(error.starts_with("Failed to parse command: "));
        if error == "Failed to parse command: Invalid command envelope" {
            invalid += 1;
        } else {
            assert_ne!(error, "Failed to parse command: ");
            syntax += 1;
        }
        assert_eq!(
            *row,
            serde_json::json!({"type":"response","success":false,"command":"parse","error":error})
        );
    }
    assert_eq!((invalid, syntax), (5, 2));
    let response = |command: &str| {
        rows.iter()
            .find(|row| row["command"] == command)
            .expect("response")
    };
    assert_eq!(
        *response("other"),
        serde_json::json!({"type":"response","id":"a","command":"other","success":false,"error":"Unknown command: other"})
    );
    let state = response("get_state");
    let data = &state["data"];
    assert_eq!(data["model"]["id"], "faux-1");
    assert!(data["sessionId"].is_string());
    assert_eq!(
        *state,
        serde_json::json!({
            "id":"🐈\u{2028}\u{2029}","type":"response","command":"get_state","success":true,
            "data":{"model":data["model"],"thinkingLevel":"off","isStreaming":false,"isCompacting":false,
            "steeringMode":"all","followUpMode":"one-at-a-time","sessionId":data["sessionId"],
            "autoCompactionEnabled":false,"messageCount":0,"pendingMessageCount":0}
        })
    );
    assert!(!root.path().join("requests.jsonl").exists());
}

#[test]
fn rpc_reports_the_resumed_session_without_a_prompt() {
    let root = Root::new();
    let faux = script("answer");
    let (_, err, status) = root.run(&["--model", "faux/faux-1", "-p", "hello"], Some(&faux), "");
    assert_eq!(status, 0, "{err}");
    let file = root.session_files().pop().expect("session");
    let text = std::fs::read_to_string(&file).expect("read");
    let last: serde_json::Value =
        serde_json::from_str(text.lines().last().expect("entry")).expect("entry");
    let mut session = std::fs::OpenOptions::new()
        .append(true)
        .open(&file)
        .expect("open");
    writeln!(session, "{}", serde_json::json!({"type":"session_info","name":"saved","id":"feed0001","parentId":last["id"]})).expect("name");
    let (out, err, status) = root.run(
        &[
            "--mode",
            "rpc",
            "--model",
            "faux/faux-1",
            "--session",
            file.to_str().expect("path"),
        ],
        Some(&faux),
        "{\"type\":\"get_state\"}\n",
    );
    assert_eq!(status, 0, "{err}");
    let response: serde_json::Value = serde_json::from_str(&out).expect("state");
    assert!(response.get("id").is_none());
    assert_eq!(response["data"]["sessionName"], "saved");
    assert_eq!(
        response["data"]["sessionFile"],
        file.to_str().expect("path")
    );
    assert_eq!(
        response["data"]["messageCount"], 3,
        "system, user, assistant"
    );
}

fn append_message_entry(
    file: &Path,
    id: &str,
    parent_id: &str,
    ts: &str,
    message: &serde_json::Value,
) {
    let mut session = std::fs::OpenOptions::new()
        .append(true)
        .open(file)
        .expect("open session");
    writeln!(
        session,
        "{}",
        serde_json::json!({
            "type": "message",
            "id": id,
            "parentId": parent_id,
            "timestamp": ts,
            "message": message,
        })
    )
    .expect("append entry");
}

/// parity: EXT-COMPOSE
#[test]
fn text_uses_only_final_role_after_resume() {
    let root = Root::new();
    let faux = script("prior answer");
    let (_, err, status) = root.run(&["--model", "faux/faux-1", "-p", "hello"], Some(&faux), "");
    assert_eq!(status, 0, "{err}");
    let file = root.session_files().pop().expect("session");
    let file_str = file.to_str().expect("path");
    let log_path = root.path().join("requests.jsonl");
    if log_path.exists() {
        std::fs::remove_file(&log_path).expect("remove log");
    }

    let resume_text = || {
        root.run(
            &[
                "--model",
                "faux/faux-1",
                "--session",
                file_str,
                "--mode",
                "text",
            ],
            Some(&faux),
            "",
        )
    };
    let (out, err, status) = resume_text();
    assert_eq!(
        (status, out.as_str(), err.as_str()),
        (0, "prior answer\n", "")
    );
    assert!(
        !log_path.exists(),
        "resume without prompt must not call provider"
    );

    let text = std::fs::read_to_string(&file).expect("read session");
    let last: serde_json::Value =
        serde_json::from_str(text.lines().last().expect("entry")).expect("entry");
    let parent_id = last["id"].as_str().expect("parent id");
    append_message_entry(
        &file,
        "feed0002",
        parent_id,
        "2026-01-02T00:00:00.000Z",
        &serde_json::json!({"role": "user", "content": "dangling", "timestamp": 1_767_323_046_000_i64}),
    );

    let (out, err, status) = resume_text();
    assert_eq!(status, 0, "{err}");
    assert_eq!(
        out, "",
        "trailing user must not fall back to earlier assistant"
    );
    assert_eq!(err, "");

    let (rpc_out, rpc_err, rpc_status) = root.run(
        &[
            "--model",
            "faux/faux-1",
            "--session",
            file_str,
            "--mode",
            "rpc",
        ],
        Some(&faux),
        "{\"type\":\"get_last_assistant_text\"}\n{\"type\":\"get_messages\"}\n",
    );
    assert_eq!(rpc_status, 0, "{rpc_err}");
    let rows: Vec<serde_json::Value> = rpc_out
        .lines()
        .map(|line| serde_json::from_str(line).expect("rpc response"))
        .collect();
    let last_text = rows
        .iter()
        .find(|row| row["command"] == "get_last_assistant_text")
        .expect("get_last_assistant_text");
    assert_eq!(last_text["data"]["text"], "prior answer");
    let messages = rows
        .iter()
        .find(|row| row["command"] == "get_messages")
        .expect("get_messages");
    let tail = messages["data"]["messages"]
        .as_array()
        .expect("messages array")
        .last()
        .expect("tail");
    assert_eq!(
        (tail["role"].as_str(), tail["content"].as_str()),
        (Some("user"), Some("dangling"))
    );

    append_message_entry(
        &file,
        "feed0003",
        "feed0002",
        "2026-01-02T00:00:01.000Z",
        &serde_json::json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "broken"}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "error", "errorMessage": "boom", "timestamp": 1_767_323_047_000_i64
        }),
    );
    let (out, err, status) = resume_text();
    assert_eq!((status, out.as_str(), err.as_str()), (1, "", "boom\n"));
    assert!(
        !log_path.exists(),
        "resuming an error must not call the provider"
    );

    append_message_entry(
        &file,
        "feed0004",
        "feed0003",
        "2026-01-02T00:00:02.000Z",
        &serde_json::json!({"role": "user", "content": "after error", "timestamp": 1_767_323_048_000_i64}),
    );

    let (out, err, status) = resume_text();
    assert_eq!((status, out.as_str(), err.as_str()), (0, "", ""));
}

#[test]
fn no_session_writes_nothing() {
    let root = Root::new();
    let (stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--no-session",
            "-p",
            "hi",
        ],
        Some(&script("ok")),
        "",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stdout, "ok\n", "stdout mismatch");
    assert!(root.session_files().is_empty(), "no-session wrote a file");
    assert!(!root.path().join("agent/sessions").exists());
}

#[test]
fn continue_does_not_mix_colliding_projects() {
    let root = Root::new();
    let faux = root.write_script(&script("ok"));
    let run = |project: &str, args: &[&str], clock, log| {
        let cwd = root.path().join(project);
        std::fs::create_dir_all(&cwd).expect("project");
        let output = root
            .command_at(args, clock)
            .current_dir(cwd)
            .env("OVO_TEST_FAUX_SCRIPT", &faux)
            .env("OVO_TEST_FAUX_LOG", root.path().join(log))
            .output()
            .expect("run");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    run(
        "a-b",
        &["--model", "faux/faux-1", "-p", "only-in-A"],
        1_767_323_045_678,
        "a.jsonl",
    );
    let file = root.session_files().pop().expect("session A");
    let before = std::fs::read(&file).expect("read A");
    run(
        "a/b",
        &["--model", "faux/faux-1", "--continue", "-p", "only-in-B"],
        1_767_323_046_678,
        "b.jsonl",
    );
    let requests = std::fs::read_to_string(root.path().join("b.jsonl")).expect("requests");
    assert!(requests.contains("only-in-B"));
    assert!(!requests.contains("only-in-A"));
    assert_eq!(std::fs::read(file).expect("read A"), before);
    assert_eq!(root.session_files().len(), 2);
}

#[test]
fn unknown_session_id_errors() {
    let root = Root::new();
    let (_o, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session",
            "deadbeef",
            "-p",
            "hi",
        ],
        Some(&script("ok")),
        "",
    );
    assert_eq!(code, 1);
    assert!(
        stderr.contains("No session found matching 'deadbeef'"),
        "{stderr}"
    );
}

#[test]
fn thinking_off_writes_exactly_one_off_entry() {
    let root = Root::new();
    let (stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-think",
            "--thinking",
            "off",
            "-p",
            "hi",
        ],
        Some(&script("ok")),
        "",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stdout, "ok\n", "stdout mismatch");
    let files = root.session_files();
    assert_eq!(files.len(), 1);
    let text = std::fs::read_to_string(&files[0]).expect("session file");
    let entries: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("line"))
        .filter(|line| line["type"] == "thinking_level_change")
        .collect();
    assert_eq!(entries.len(), 1, "{text}");
    assert_eq!(entries[0]["thinkingLevel"], "off");
}

#[test]
fn missing_session_cwd_errors_without_error_prefix() {
    let root = Root::new();
    let (_stdout, stderr, code) = root.run(
        &["--provider", "faux", "--model", "faux-1", "-p", "hi"],
        Some(&script("ok")),
        "",
    );
    assert_eq!(code, 0, "{stderr}");
    let file = root.session_files().into_iter().next().expect("session");
    let original = std::fs::read_to_string(&file).expect("read");
    let work = root.path().join("work").to_string_lossy().into_owned();
    let gone = root.path().join("gone").to_string_lossy().into_owned();
    std::fs::write(&file, original.replace(&work, &gone)).expect("rewrite");
    let cwd = root.path().join("work");
    let moved = root.path().join("moved.jsonl");
    std::fs::copy(&file, &moved).expect("copy");
    let (_stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session",
            moved.to_str().expect("path"),
            "-p",
            "hi",
        ],
        Some(&script("ok")),
        "",
    );
    assert_eq!(code, 1, "{stderr}");
    let expected = format!(
        "Stored session working directory does not exist: {gone}\nSession file: {}\nCurrent working directory: {}",
        moved.display(),
        cwd.display()
    );
    assert!(stderr.starts_with(&expected), "{stderr} vs {expected}");
    assert!(!stderr.starts_with("Error: Stored session"), "{stderr}");
}

#[test]
fn sigterm_and_sigint_kill_the_child_tree() {
    for (signal, code) in [("SIGTERM", 143), ("SIGINT", 130)] {
        let root = Root::new();
        let pid_file = root.path().join("work/pids.txt");
        let tool_call = serde_json::json!({
            "role": "assistant",
            "content": [{"type": "toolCall", "id": "c1", "name": "bash",
                "arguments": {"command": "sh -c 'echo $$ > PIDFILE; sleep 31 & echo $! >> PIDFILE; echo started > started.txt; wait'".replace("PIDFILE", pid_file.to_str().expect("path"))}}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "toolUse", "timestamp": 1_767_323_045_678_i64,
        });
        let content = serde_json::json!({
            "models": [{"id":"faux-1"}], "responses": [tool_call],
        })
        .to_string();
        let script_path = root.write_script(&content);
        let mut command = root.command(&["--provider", "faux", "--model", "faux-1", "-p", "run"]);
        command.env("OVO_TEST_FAUX_SCRIPT", &script_path);
        let mut child = command.spawn().expect("spawn");
        drop(child.stdin.take());
        let marker = root.path().join("work/started.txt");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !marker.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(marker.exists(), "{signal}: command never started");
        std::thread::sleep(std::time::Duration::from_millis(300));
        drop(
            Command::new("kill")
                .args(["-s", signal, &child.id().to_string()])
                .status(),
        );
        let output = child.wait_with_output().expect("wait");
        assert_eq!(output.status.code(), Some(code), "{signal}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(stderr, "This operation was aborted\n", "{signal}");
        // No pid from the child tree survives: polled until every pid is
        // gone or a deadline far beyond any teardown latency, so machine
        // load cannot turn "killed" into "survived".
        let pids = std::fs::read_to_string(&pid_file).unwrap_or_default();
        for pid in pids.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let alive = || {
                Command::new("kill")
                    .args(["-0", pid])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            };
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while alive() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            assert!(!alive(), "{signal}: pid {pid} survived");
        }
        // Last two session entries: aborted tool result, then aborted assistant.
        let files = root.session_files();
        assert_eq!(files.len(), 1, "{signal}");
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&files[0])
            .expect("session")
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        let last = &lines[lines.len() - 1];
        let prev = &lines[lines.len() - 2];
        assert_eq!(
            prev["message"]["role"].as_str(),
            Some("toolResult"),
            "{signal}: {prev}"
        );
        assert_eq!(
            last["message"]["role"].as_str(),
            Some("assistant"),
            "{signal}"
        );
        assert_eq!(
            last["message"]["stopReason"].as_str(),
            Some("aborted"),
            "{signal}"
        );
    }
}

#[test]
fn interop_pi_to_ovo() {
    // `/// parity: HARNESS-PRINT` — the print-continue case's step-1 session
    // (pi-written), continued by ovo.
    let case = ovo_testkit::support::vector_cases("vectors/harness/print.json")
        .into_iter()
        .find(|c| c["name"].as_str() == Some("print-continue"))
        .expect("case");
    let step1 = &case["expected"]["steps"][0];
    let step2 = &case["expected"]["steps"][1];
    let (session_key, lines) = step1["sessions"]
        .as_object()
        .expect("sessions")
        .iter()
        .next()
        .expect("one session");

    let root = Root::new();
    // Materialise the pi-written session under ovo's agent dir, undoing the
    // $ROOT/$ENCODED_ROOT normalisation against this test's root.
    let encoded_inner = {
        let cwd = root.path().to_string_lossy().into_owned();
        let stripped = cwd.trim_prefix('/');
        stripped
            .chars()
            .map(|c| {
                if matches!(c, '/' | '\\' | ':') {
                    '-'
                } else {
                    c
                }
            })
            .collect::<String>()
    };
    let real_key = session_key
        .replace("$ENCODED_ROOT", &encoded_inner)
        .replace("$ROOT", &root.path().to_string_lossy());
    let target = root.path().join(&real_key);
    std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
    let mut content = String::new();
    for line in lines.as_array().expect("lines") {
        let mut line = line.clone();
        // cwd inside the header points at the original $ROOT/work.
        if let Some(cwd) = line.get("cwd").and_then(serde_json::Value::as_str) {
            let cwd = cwd.replace("$ROOT", &root.path().to_string_lossy());
            line["cwd"] = serde_json::Value::String(cwd);
        }
        content.push_str(&line.to_string());
        content.push('\n');
    }
    std::fs::write(&target, content).expect("session write");

    let responses = &step2["responses"];
    let script_content = serde_json::json!({
        "models": [{"id":"faux-1"},{"id":"faux-think","reasoning":true}],
        "responses": responses,
    })
    .to_string();
    let argv: Vec<String> = step2["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|a| a.as_str().expect("arg").to_owned())
        .collect();
    let argv_ref: Vec<&str> = argv.iter().map(String::as_str).collect();
    let (stdout, stderr, code) = root.run(&argv_ref, Some(&script_content), "");
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        stdout,
        step2["stdout"].as_str().expect("stdout"),
        "{stderr}"
    );
}

fn normalize_placeholders(value: &mut serde_json::Value, root: &Root) {
    let root_text = root.path().to_string_lossy().into_owned();
    let cwd = root_text.clone();
    let stripped = cwd.trim_prefix('/');
    let encoded: String = stripped
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    fn walk(value: &mut serde_json::Value, root_text: &str, encoded: &str) {
        match value {
            serde_json::Value::String(text) => {
                *text = text
                    .replace(encoded, "$ENCODED_ROOT")
                    .replace(root_text, "$ROOT");
            }
            serde_json::Value::Object(map) => {
                let keys: Vec<String> = map.keys().cloned().collect();
                for key in keys {
                    let replacement = key
                        .replace(encoded, "$ENCODED_ROOT")
                        .replace(root_text, "$ROOT");
                    if let Some(mut child) = map.shift_remove(&key) {
                        walk(&mut child, root_text, encoded);
                        map.insert(replacement, child);
                    }
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(item, root_text, encoded);
                }
            }
            _ => {}
        }
    }
    walk(value, &root_text, &encoded);
}

/// parity: HARNESS-COMPACTION-PRINT
#[test]
fn interop_pi_compacted_to_ovo() {
    // Materialise pi's step-1 session of `print-threshold-compaction` and
    // continue it with ovo exactly as pi's step 2.
    let case = ovo_testkit::support::vector_cases("vectors/harness/compaction-print.json")
        .into_iter()
        .find(|c| c["name"].as_str() == Some("print-threshold-compaction"))
        .expect("case");
    let input = &case["input"];
    let step1 = &case["expected"]["steps"][0];
    let step2 = &case["expected"]["steps"][1];
    let (session_key, lines) = step1["sessions"]
        .as_object()
        .expect("sessions")
        .iter()
        .next()
        .expect("one session");

    let root = Root::new();
    for (file, text) in input["files"].as_object().expect("files") {
        std::fs::write(
            root.path().join("work").join(file),
            text.as_str().expect("file"),
        )
        .expect("write work file");
    }
    let cwd = root.path().to_string_lossy().into_owned();
    let stripped = cwd.trim_prefix('/');
    let encoded_inner: String = stripped
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    let real_key = session_key
        .replace("$ENCODED_ROOT", &encoded_inner)
        .replace("$ROOT", &root.path().to_string_lossy());
    let target = root.path().join(&real_key);
    std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
    let mut content = String::new();
    for line in lines.as_array().expect("lines") {
        let mut line = line.clone();
        substitute_placeholders_in_value(&mut line, &root.path().to_string_lossy(), &encoded_inner);
        content.push_str(&ovo_ai::json::to_string(&line).expect("line json"));
        content.push('\n');
    }
    std::fs::write(&target, content).expect("session write");

    let script_content = serde_json::json!({
        "models": input["models"],
        "responses": step2["responses"],
    })
    .to_string();
    let argv: Vec<String> = step2["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|a| a.as_str().expect("arg").to_owned())
        .collect();
    let argv_ref: Vec<&str> = argv.iter().map(String::as_str).collect();
    let t0 = input["t0"].as_i64().expect("t0");
    let (stdout, stderr, code) = root.run_at(&argv_ref, &script_content, "", t0 + 1000);
    assert_eq!(code, step2["exitCode"].as_i64().expect("exit") as i32);
    assert_eq!(
        stdout,
        step2["stdout"].as_str().expect("stdout"),
        "{stderr}"
    );
    assert_eq!(stderr, step2["stderr"].as_str().expect("stderr"));

    let mut requests: Vec<serde_json::Value> =
        std::fs::read_to_string(root.path().join("requests.jsonl"))
            .expect("requests")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("request json"))
            .collect();
    let mut actual_requests = serde_json::Value::Array(std::mem::take(&mut requests));
    normalize_placeholders(&mut actual_requests, &root);
    let mut diffs = Vec::new();
    common::compare("requests", &actual_requests, &step2["requests"], &mut diffs);

    let mut actual_sessions = serde_json::Map::new();
    for path in root.session_files() {
        let relative = path
            .strip_prefix(root.path())
            .expect("relative")
            .to_string_lossy()
            .into_owned();
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(path)
            .expect("session")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("line json"))
            .collect();
        actual_sessions.insert(relative, serde_json::Value::Array(lines));
    }
    let mut sessions = serde_json::Value::Object(actual_sessions);
    normalize_placeholders(&mut sessions, &root);
    common::compare("sessions", &sessions, &step2["sessions"], &mut diffs);
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}

fn substitute_placeholders_in_value(value: &mut serde_json::Value, root: &str, encoded: &str) {
    match value {
        serde_json::Value::String(text) => {
            *text = text
                .replace("$ENCODED_ROOT", encoded)
                .replace("$ROOT", root);
        }
        serde_json::Value::Object(map) => {
            for child in map.values_mut() {
                substitute_placeholders_in_value(child, root, encoded);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                substitute_placeholders_in_value(item, root, encoded);
            }
        }
        _ => {}
    }
}

#[cfg(unix)]
mod json_pipe {
    use std::io::{BufRead, BufReader};
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::{Root, script};

    fn start(
        root: &Root,
        workers: &str,
        batches: Vec<Vec<serde_json::Value>>,
        prompt: &str,
    ) -> Child {
        let mut scenario: serde_json::Value =
            serde_json::from_str(&script("done")).expect("script");
        for calls in batches.into_iter().rev() {
            let mut tools = scenario["responses"][0].clone();
            tools["content"] = calls.into();
            tools["stopReason"] = "toolUse".into();
            scenario["responses"]
                .as_array_mut()
                .expect("responses")
                .insert(0, tools);
        }
        let mut child = root
            .command(&[
                "--provider",
                "faux",
                "--model",
                "faux-1",
                "--mode",
                "json",
                "--no-session",
                prompt,
            ])
            .env(
                "OVO_TEST_FAUX_SCRIPT",
                root.write_script(&scenario.to_string()),
            )
            .env("TOKIO_WORKER_THREADS", workers)
            .spawn()
            .expect("spawn");
        drop(child.stdin.take());
        child
    }

    fn bash(id: &str, command: &str) -> serde_json::Value {
        json!({"type":"toolCall","id":id,"name":"bash","arguments":{"command":command}})
    }

    fn wait_for_exit(mut child: Child, code: i32) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = child.try_wait().expect("poll") {
                assert_eq!(status.code(), Some(code), "unexpected exit {status}");
                return;
            }
            if Instant::now() >= deadline {
                child.kill().expect("kill stuck child");
                child.wait().expect("reap");
                panic!("ovo hung with blocked or closed stdout");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    #[test]
    fn broken_pipe_during_a_batch_larger_than_the_prompt_channel() {
        let root = Root::new();
        let mut calls = vec![bash("first", "sleep 0.3")];
        calls.extend((0..140).map(|i| {
            json!({
                "type": "toolCall", "id": format!("r{i}"), "name": "read",
                "arguments": {"path": "missing"}
            })
        }));
        let mut child = start(&root, "2", vec![calls], "batch");
        let stdout = BufReader::new(child.stdout.take().expect("pipe"));
        assert!(stdout.lines().any(|line| {
            line.expect("event")
                .contains("\"type\":\"tool_execution_start\"")
        }));
        wait_for_exit(child, 1);
    }

    fn signal(child: &Child, name: &str) {
        assert!(
            Command::new("kill")
                .args(["-s", name, &child.id().to_string()])
                .status()
                .expect("kill")
                .success(),
            "send {name}"
        );
    }

    fn stalled(root: &Root) -> Child {
        let child = start(
            root,
            "2",
            vec![
                vec![bash("first", "touch started; sleep 30")],
                vec![bash("second", "touch later")],
            ],
            &"x".repeat(120_000),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !root.path().join("work/started").exists() {
            assert!(Instant::now() < deadline, "tool never started");
            std::thread::sleep(Duration::from_millis(25));
        }
        signal(&child, "SIGTERM");
        std::thread::sleep(Duration::from_millis(300));
        child
    }

    #[test]
    fn signal_stops_tools_before_stdout_resumes() {
        let root = Root::new();
        let output = stalled(&root).wait_with_output().expect("wait");
        assert_eq!(output.status.code(), Some(143));
        assert!(!root.path().join("work/later").exists());
        let stdout = String::from_utf8(output.stdout).expect("stdout");
        assert!(stdout.contains("tool_execution_start"));
        assert!(!stdout.contains("tool_execution_end"));
    }

    #[test]
    fn repeated_term_forces_exit_during_drain() {
        let root = Root::new();
        let child = stalled(&root);
        signal(&child, "SIGTERM");
        wait_for_exit(child, 143);
    }

    #[test]
    fn blocked_stdout_leaves_the_only_worker_available() {
        let root = Root::new();
        let mut child = start(
            &root,
            "1",
            vec![vec![bash("first", "true")]],
            &"x".repeat(120_000),
        );
        let mut header = String::new();
        BufReader::new(child.stdout.as_mut().expect("pipe"))
            .read_line(&mut header)
            .expect("header");
        assert!(header.contains("session"));
        std::thread::sleep(Duration::from_millis(300));
        signal(&child, "SIGTERM");
        std::thread::sleep(Duration::from_millis(300));
        signal(&child, "SIGHUP");
        wait_for_exit(child, 129);
    }
}

fn write_flag_spec(root: &Root, ext_log: &Path) -> PathBuf {
    let ext_spec = root.path().join("extensions.json");
    std::fs::write(
        &ext_spec,
        serde_json::json!({
            "log": ext_log,
            "extensions": [
                {
                    "id": "primary",
                    "kind": "linked",
                    "flags": [
                        {
                            "name": "strict",
                            "type": "boolean",
                            "default": false,
                            "description": "Enable strict mode"
                        },
                        {
                            "name": "label",
                            "type": "string",
                            "default": "default-label"
                        },
                        {
                            "name": "tag",
                            "type": "string",
                            "description": "Tag value"
                        }
                    ]
                },
                {
                    "id": "replaceable",
                    "kind": "replaceable",
                    "flags": [
                        {
                            "name": "strict",
                            "type": "string",
                            "default": "displaced"
                        },
                        {
                            "name": "only-replaceable",
                            "type": "boolean",
                            "default": true,
                            "description": "Should be displaced"
                        }
                    ]
                }
            ]
        })
        .to_string(),
    )
    .expect("spec");
    ext_spec
}

fn run_with_extensions(
    root: &Root,
    ext_spec: &Path,
    argv: &[&str],
    script_content: Option<&str>,
) -> (String, String, i32) {
    let mut command = root.command(argv);
    command.env("OVO_TEST_FAUX_EXTENSIONS", ext_spec);
    if let Some(content) = script_content {
        command
            .env("OVO_TEST_FAUX_SCRIPT", root.write_script(content))
            .env("OVO_TEST_FAUX_LOG", root.path().join("requests.jsonl"));
    }
    let mut child = command.spawn().expect("spawn");
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

fn read_ext_log(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .expect("ext log")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("json"))
        .collect()
}

/// parity: EXT-FLAGS
#[test]
fn extension_flags() {
    let root = Root::new();
    let ext_log = root.path().join("ext-events.jsonl");
    let ext_spec = write_flag_spec(&root, &ext_log);
    let displaced_warning =
        "Warning: replaceable (register): built-in displaced by another extension\n";

    let (stdout, stderr, code) = run_with_extensions(&root, &ext_spec, &["--help"], None);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("Extension CLI Flags:"), "{stdout}");
    assert!(
        stdout.contains("  --strict") && stdout.contains("Enable strict mode"),
        "{stdout}"
    );
    assert!(
        stdout.contains("  --label <value>") && stdout.contains("Registered by primary"),
        "{stdout}"
    );
    assert!(
        stdout.contains("  --tag <value>") && stdout.contains("Tag value"),
        "{stdout}"
    );
    assert!(!stdout.contains("--only-replaceable"), "{stdout}");
    assert!(!ext_log.exists(), "help must not fire session_start");

    let faux = script("ok");
    let cases = [
        (
            &["--unknown", "-p", "hi", "--model", "faux/faux-1"][..],
            "Error: Unknown option: --unknown\n",
        ),
        (
            &["--only-replaceable", "-p", "hi", "--model", "faux/faux-1"][..],
            "Error: Unknown option: --only-replaceable\n",
        ),
        (
            &["--label"][..],
            "Error: Extension flag \"--label\" requires a value\n",
        ),
        (
            &["--label", "-p", "hi", "--model", "faux/faux-1"][..],
            "Error: Extension flag \"--label\" requires a value\n",
        ),
        (
            &["--mode", "rpc", "--unknown"][..],
            "Error: Unknown option: --unknown\n",
        ),
    ];
    for (argv, error) in cases {
        let (_, stderr, code) = run_with_extensions(&root, &ext_spec, argv, Some(&faux));
        assert_eq!(code, 1, "{argv:?}");
        assert_eq!(stderr, format!("{displaced_warning}{error}"), "{argv:?}");
        assert!(!ext_log.exists(), "{argv:?}");
        assert_eq!(root.session_files(), Vec::<PathBuf>::new(), "{argv:?}");
        assert!(!root.path().join("requests.jsonl").exists(), "{argv:?}");
    }

    let (stdout, stderr, code) = run_with_extensions(
        &root,
        &ext_spec,
        &[
            "--strict",
            "--label",
            "first",
            "--label",
            "second",
            "--tag=final",
            "--model",
            "faux/faux-1",
            "-p",
            "hi",
        ],
        Some(&faux),
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stdout, "ok\n", "stdout mismatch");
    assert_eq!(
        read_ext_log(&ext_log),
        vec![serde_json::json!({
            "event": "session_start",
            "owner": "primary",
            "flags": {"strict": true, "label": "second", "tag": "final"}
        })]
    );

    std::fs::remove_file(&ext_log).expect("clear log");
    let (_, stderr, code) = run_with_extensions(
        &root,
        &ext_spec,
        &["--no-session", "--model", "faux/faux-1", "-p", "hi"],
        Some(&faux),
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        read_ext_log(&ext_log),
        vec![serde_json::json!({
            "event": "session_start",
            "owner": "primary",
            "flags": {"strict": false, "label": "default-label", "tag": null}
        })]
    );
}

#[cfg(unix)]
fn run_with_terminal(root: &Root, ext_spec: Option<&Path>, argv: &[&str]) -> (String, String, i32) {
    use std::ffi::OsStr;
    use std::io::Read as _;
    use std::os::unix::ffi::OsStrExt as _;

    use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};

    let controller_fd = openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).expect("openpt");
    grantpt(&controller_fd).expect("grantpt");
    unlockpt(&controller_fd).expect("unlockpt");
    let slave_name = ptsname(&controller_fd, Vec::new()).expect("ptsname");
    let slave_path = Path::new(OsStr::from_bytes(slave_name.as_bytes()));
    let terminal = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(slave_path)
        .expect("open pty slave");
    let terminal_out = terminal.try_clone().expect("clone pty slave");

    let mut command = root.command(argv);
    if let Some(spec) = ext_spec {
        command.env("OVO_TEST_FAUX_EXTENSIONS", spec);
    }
    command
        .stdin(Stdio::from(terminal))
        .stdout(Stdio::from(terminal_out))
        .stderr(Stdio::piped());
    let child = command.spawn().expect("spawn with pty");
    drop(command);

    let mut controller = std::fs::File::from(controller_fd);
    let reader = std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match controller.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&buf[..n]),
                // Linux reports EIO when the last slave handle closes.
                Err(error) if error.raw_os_error() == Some(5) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => panic!("read pty controller: {error}"),
            }
        }
        out
    });

    let output = child.wait_with_output().expect("wait with pty");
    let stdout = reader.join().expect("join pty reader");
    (
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

/// parity: EXT-FLAGS
#[cfg(unix)]
#[test]
fn extension_flags_in_terminal() {
    let root = Root::new();
    let ext_log = root.path().join("ext-events.jsonl");
    let ext_spec = write_flag_spec(&root, &ext_log);
    let displaced_warning =
        "Warning: replaceable (register): built-in displaced by another extension\n";
    let interactive = "Interactive mode is not available in ovo yet. Use -p \"<prompt>\".\n";

    let cases = [
        (
            None,
            &["--bogus"][..],
            "Error: Unknown option: --bogus\n".to_owned(),
        ),
        (
            Some(ext_spec.as_path()),
            &["--bogus"][..],
            format!("{displaced_warning}Error: Unknown option: --bogus\n"),
        ),
        (
            Some(ext_spec.as_path()),
            &["--only-replaceable"][..],
            format!("{displaced_warning}Error: Unknown option: --only-replaceable\n"),
        ),
        (
            Some(ext_spec.as_path()),
            &["--label"][..],
            format!("{displaced_warning}Error: Extension flag \"--label\" requires a value\n"),
        ),
        (
            Some(ext_spec.as_path()),
            &["--strict"][..],
            interactive.to_owned(),
        ),
        (
            Some(ext_spec.as_path()),
            &["--label", "ok"][..],
            interactive.to_owned(),
        ),
    ];

    for (spec, argv, expected_stderr) in cases {
        let (stdout, stderr, code) = run_with_terminal(&root, spec, argv);
        assert_eq!(code, 1, "{argv:?}");
        assert_eq!(stdout, "", "{argv:?}");
        assert_eq!(stderr, expected_stderr, "{argv:?}");
        assert!(!ext_log.exists(), "{argv:?} must not fire session_start");
        assert_eq!(root.session_files(), Vec::<PathBuf>::new(), "{argv:?}");
    }
}

/// parity: AI-CATALOG-REMOTE
#[tokio::test]
async fn catalog_offline() {
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let root = Root::new();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Fri, 01 Jan 2027 00:00:00 GMT")
                .set_body_json(serde_json::json!([{
                    "id": "gpt-cli-updated",
                    "name": "CLI Updated",
                    "api": "openai-responses",
                    "provider": "openai",
                    "baseUrl": "https://api.openai.com/v1",
                    "reasoning": false,
                    "input": ["text"],
                    "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
                    "contextWindow": 128_000,
                    "maxTokens": 16_384
                }])),
        )
        .mount(&server)
        .await;
    let agent = root.path().join("agent");
    std::fs::write(
        agent.join("models.json"),
        serde_json::json!({
            "providers": {
                "openai": { "apiKey": "synthetic-openai-key" }
            }
        })
        .to_string(),
    )
    .expect("models.json");
    let script_path = root.write_script(&script("ok"));

    // `--offline`, empty `PI_OFFLINE=""`, and `OVO_OFFLINE=1` perform zero GETs.
    for (argv, env_pair) in [
        (vec!["--mode", "rpc", "--offline"], None),
        (vec!["--mode", "rpc"], Some(("PI_OFFLINE", ""))),
        (vec!["--mode", "rpc"], Some(("OVO_OFFLINE", "1"))),
    ] {
        let mut command = root.command(&argv);
        command
            .env("OVO_TEST_CATALOG_BASE_URL", server.uri())
            .env("OVO_TEST_FAUX_SCRIPT", &script_path);
        if let Some((key, value)) = env_pair {
            command.env(key, value);
        }
        let mut child = command.spawn().expect("spawn rpc");
        drop(child.stdin.take());
        let output = child.wait_with_output().expect("wait");
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        0
    );

    // `ovo update --models` refreshes `models-store.json` and prints confirmation.
    let mut update = root.command(&["update", "--models"]);
    update.env("OVO_TEST_CATALOG_BASE_URL", server.uri());
    let output = update.output().expect("update --models");
    assert!(
        output.status.success(),
        "update stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "Model catalogs refreshed\n"
    );
    let saved = std::fs::read_to_string(agent.join("models-store.json")).expect("store");
    assert!(saved.contains("gpt-cli-updated"));

    // Failing refresh exits non-zero and preserves existing models-store.json bytes.
    let before = std::fs::read(agent.join("models-store.json")).expect("before");
    let fail_srv = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&fail_srv)
        .await;
    let mut fail = root.command(&["update", "--models"]);
    fail.env("OVO_TEST_CATALOG_BASE_URL", fail_srv.uri());
    let failed = fail.output().expect("failing update");
    assert!(!failed.status.success());
    assert_eq!(
        std::fs::read(agent.join("models-store.json")).expect("after"),
        before
    );
}

/// parity: HARNESS-ARGS
#[test]
fn cli_session_and_builtin_tool_args() {
    let root = Root::new();
    let other_dir = root.path().join("other-project");
    std::fs::create_dir_all(&other_dir).expect("other-project");
    let script_content = script("ok");
    let script_path = root.write_script(&script_content);
    let log_path = root.path().join("faux.log");

    assert_exact_session_id_and_name(&root, &script_content);
    assert_session_arg_conflicts(&root, &script_content);
    assert_cross_project_fork(&root, &other_dir, &script_content, &script_path);
    assert_no_builtin_tools_keeps_extension_tool(&root, &script_path, &log_path);
}

fn assert_exact_session_id_and_name(root: &Root, script_content: &str) {
    let (stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session-id",
            "alpha-long",
            "--name",
            "  My\tSession  ",
            "-p",
            "hi",
        ],
        Some(script_content),
        "",
    );
    assert_eq!(code, 0, "create --session-id failed: {stderr}");
    assert_eq!(stdout, "ok\n", "stdout mismatch");
    assert!(
        stderr.contains(
            "Warning: No project session found with id 'alpha-long'; creating a new session with that id."
        ),
        "expected missing session-id warning: {stderr}"
    );
    let files = root.session_files();
    assert_eq!(files.len(), 1, "expected 1 session file: {files:?}");
    let alpha_text = std::fs::read_to_string(&files[0]).expect("read alpha");
    let alpha_lines: Vec<serde_json::Value> = alpha_text
        .lines()
        .map(|line| serde_json::from_str(line).expect("json"))
        .collect();
    assert_eq!(alpha_lines[0]["id"], "alpha-long", "header id mismatch");
    assert!(
        alpha_lines
            .iter()
            .any(|row| row["type"] == "session_info" && row["name"] == "My\tSession"),
        "expected normalized session_info entry: {alpha_text}"
    );

    let (_stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session-id",
            "alpha-long",
            "-p",
            "again",
        ],
        Some(script_content),
        "",
    );
    assert_eq!(code, 0, "reopen exact --session-id failed: {stderr}");
    assert!(
        !stderr.contains("creating a new session with that id"),
        "unexpected warning on exact reopen: {stderr}"
    );
    assert_eq!(
        root.session_files().len(),
        1,
        "expected 1 session file on reopen"
    );

    let (_stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session-id",
            "alpha",
            "-p",
            "prefix",
        ],
        Some(script_content),
        "",
    );
    assert_eq!(code, 0, "prefix --session-id failed: {stderr}");
    assert!(
        stderr.contains(
            "Warning: No project session found with id 'alpha'; creating a new session with that id."
        ),
        "prefix must not match longer sibling: {stderr}"
    );
    assert_eq!(
        root.session_files().len(),
        2,
        "expected 2 session files after prefix id"
    );

    let (stdout, stderr, code) = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--no-session",
            "--session-id",
            "ephemeral-id",
            "--mode",
            "json",
            "-p",
            "ephemeral",
        ],
        Some(script_content),
        "",
    );
    assert_eq!(code, 0, "--no-session --session-id failed: {stderr}");
    let header: serde_json::Value =
        serde_json::from_str(stdout.lines().next().expect("json header")).expect("header json");
    assert_eq!(header["id"], "ephemeral-id", "ephemeral header id mismatch");
    assert_eq!(
        root.session_files().len(),
        2,
        "ephemeral session must not write file"
    );
}

fn assert_session_arg_conflicts(root: &Root, script_content: &str) {
    for (argv, expected) in [
        (
            vec!["--session-id", "x", "--session", "y", "-p", "hi"],
            "--session-id cannot be combined with --session",
        ),
        (
            vec!["--session-id", "x", "--continue", "-p", "hi"],
            "--session-id cannot be combined with --continue",
        ),
        (
            vec!["--fork", "alpha-long", "--session", "y", "-p", "hi"],
            "--fork cannot be combined with --session",
        ),
        (
            vec!["--fork", "alpha-long", "--continue", "-p", "hi"],
            "--fork cannot be combined with --continue",
        ),
        (
            vec!["--fork", "alpha-long", "--no-session", "-p", "hi"],
            "--fork cannot be combined with --no-session",
        ),
        (
            vec![
                "--fork",
                "alpha-long",
                "--session-id",
                "alpha-long",
                "-p",
                "hi",
            ],
            "Session already exists with id 'alpha-long'",
        ),
        (
            vec!["--fork", "does-not-exist", "-p", "hi"],
            "No session found matching 'does-not-exist'",
        ),
        (
            vec!["--name", "   \t  ", "-p", "hi"],
            "--name requires a non-empty value",
        ),
        (
            vec!["--session-id", "../escape", "-p", "hi"],
            "Session id must be non-empty",
        ),
    ] {
        let (_stdout, stderr, code) = root.run(&argv, Some(script_content), "");
        assert_eq!(code, 1, "expected exit 1 for {argv:?}, stderr={stderr}");
        assert!(
            stderr.contains(expected),
            "expected {expected:?} in stderr for {argv:?}, got: {stderr}"
        );
        assert_eq!(
            root.session_files().len(),
            2,
            "conflict/error for {argv:?} must not create files"
        );
    }
}

fn assert_cross_project_fork(
    root: &Root,
    other_dir: &Path,
    script_content: &str,
    script_path: &Path,
) {
    let other_before = root.run(
        &[
            "--provider",
            "faux",
            "--model",
            "faux-1",
            "--session-id",
            "cross-src",
            "-p",
            "from-other",
        ],
        Some(script_content),
        "",
    );
    assert_eq!(
        other_before.2, 0,
        "seed cross-src failed: {}",
        other_before.1
    );
    let cross_file = root
        .session_files()
        .into_iter()
        .find(|p| {
            std::fs::read_to_string(p)
                .unwrap_or_default()
                .contains("\"cross-src\"")
        })
        .expect("cross-src file");
    let cross_bytes = std::fs::read(&cross_file).expect("cross bytes");
    let mut fork_cmd = root.command(&[
        "--provider",
        "faux",
        "--model",
        "faux-1",
        "--fork",
        "cross-src",
        "--session-id",
        "cross-forked",
        "-n",
        "Forked",
        "-p",
        "after-fork",
    ]);
    fork_cmd
        .current_dir(other_dir)
        .stdin(Stdio::null())
        .env("OVO_TEST_FAUX_SCRIPT", script_path);
    let fork_out = fork_cmd.output().expect("run cross fork");
    assert!(
        fork_out.status.success(),
        "cross fork failed: {}",
        String::from_utf8_lossy(&fork_out.stderr)
    );
    assert_eq!(
        std::fs::read(&cross_file).expect("cross bytes after"),
        cross_bytes,
        "source session must remain untouched"
    );
    let forked_file = root
        .session_files()
        .into_iter()
        .find(|p| {
            std::fs::read_to_string(p)
                .unwrap_or_default()
                .contains("\"cross-forked\"")
        })
        .expect("cross-forked file");
    let forked_header: serde_json::Value = serde_json::from_str(
        std::fs::read_to_string(&forked_file)
            .expect("read forked")
            .lines()
            .next()
            .expect("header"),
    )
    .expect("header json");
    assert_eq!(
        forked_header["cwd"],
        other_dir.to_string_lossy().into_owned(),
        "forked cwd mismatch"
    );
    assert_eq!(
        forked_header["parentSession"],
        cross_file.to_string_lossy().into_owned(),
        "forked parentSession mismatch"
    );
}

fn assert_no_builtin_tools_keeps_extension_tool(root: &Root, script_path: &Path, log_path: &Path) {
    let ext_spec = root.path().join("ext-tools.json");
    std::fs::write(
        &ext_spec,
        serde_json::json!({
            "extensions": [{
                "id": "ext-custom",
                "tools": [{ "name": "ext_echo", "description": "Custom extension echo tool" }]
            }]
        })
        .to_string(),
    )
    .expect("ext spec");
    for (flags, expect_read, expect_ext_echo) in [
        (vec!["-nbt"], false, true),
        (vec!["--no-builtin-tools"], false, true),
        (vec!["--no-tools", "--no-builtin-tools"], false, false),
    ] {
        drop(std::fs::remove_file(log_path));
        let mut argv = vec!["--provider", "faux", "--model", "faux-1", "--no-session"];
        argv.extend(flags.iter().copied());
        argv.extend(["-p", "check tools"]);
        let mut cmd = root.command(&argv);
        cmd.stdin(Stdio::null())
            .env("OVO_TEST_FAUX_SCRIPT", script_path)
            .env("OVO_TEST_FAUX_LOG", log_path)
            .env("OVO_TEST_FAUX_EXTENSIONS", &ext_spec);
        let out = cmd.output().expect("run tool flags");
        assert!(
            out.status.success(),
            "{flags:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let log = std::fs::read_to_string(log_path).expect("faux log");
        let first: serde_json::Value =
            serde_json::from_str(log.lines().next().expect("log line")).expect("log json");
        let tool_names: Vec<&str> = first["context"]["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|msg| {
                msg["toolsAdded"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|t| t["name"].as_str())
            })
            .collect();
        assert_eq!(
            tool_names.contains(&"read"),
            expect_read,
            "{flags:?} tools={tool_names:?}"
        );
        assert_eq!(
            tool_names.contains(&"ext_echo"),
            expect_ext_echo,
            "{flags:?} tools={tool_names:?}"
        );
    }
}
