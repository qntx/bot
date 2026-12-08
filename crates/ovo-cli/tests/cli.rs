//! Design §6.2 — rejected flags, session selection, signals with child trees,
//! hygiene, and the pi→ovo interop direction.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::shadow_unrelated,
    clippy::option_if_let_else,
    clippy::disallowed_methods,
    reason = "subprocess integration tests"
)]

use std::io::Write;
use std::path::{Path, PathBuf};

/// `scenarioRoot` in generate-harness.ts: the scenario root is exactly 128
/// characters long on every machine (a padding directory inside the mkdtemp
/// dir), because faux prompt-token usage counts the cwd characters inside
/// the system prompt.
fn padded_root(temp: &Path) -> PathBuf {
    let dir_len = temp.to_string_lossy().len();
    let padding = 128usize
        .checked_sub(dir_len + 1)
        .filter(|p| *p >= 1)
        .expect("scenario root base is too long for 128 characters");
    let root = temp.join("r".repeat(padding));
    std::fs::create_dir(&root).expect("padding dir");
    root
}
use std::process::{Command, Stdio};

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
            .env("OVO_TEST_CLOCK_MS", "1767323045678")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(
        &self,
        argv: &[&str],
        script_content: Option<&str>,
        stdin_text: &str,
    ) -> (String, String, i32) {
        if let Some(content) = script_content {
            let script = self.write_script(content);
            let log = self.path().join("requests.jsonl");
            let mut command = self.command(argv);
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
        } else {
            let mut child = self.command(argv).spawn().expect("spawn");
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

#[test]
fn rejected_upstream_flags_name_the_flag() {
    for (argv, token) in [
        (vec!["--mode", "json", "-p", "q"], "--mode"),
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
    assert_eq!(stdout, "ok\n");
    assert!(root.session_files().is_empty(), "no-session wrote a file");
    assert!(!root.path().join("agent/sessions").exists());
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
    assert_eq!(stdout, "ok\n");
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
        let stripped = cwd.strip_prefix('/').unwrap_or(&cwd);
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
