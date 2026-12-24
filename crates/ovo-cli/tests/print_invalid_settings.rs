//! Contract proof for print mode with invalid settings, through the compiled
//! `ovo` binary: upstream's print mode never exercises the validation, so no
//! differential vector can carry this behavior.
//!
//! parity: HARNESS-SESSION

#![expect(
    clippy::expect_used,
    clippy::tests_outside_test_module,
    clippy::unreadable_literal,
    reason = "test harness setup uses expect for concise failure messages"
)]

use std::process::{Command, Stdio};

fn answer(text: &str) -> serde_json::Value {
    serde_json::json!({
        "role": "assistant",
        "content": [{ "type": "text", "text": text }],
        "api": "faux",
        "provider": "faux",
        "model": "faux-1",
        "usage": {
            "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0,
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 }
        },
        "stopReason": "stop",
        "timestamp": 1767323045678i64,
    })
}

struct PrintRun {
    stdout: String,
    stderr: String,
    exit_code: Option<i32>,
    requests: String,
    user_messages: usize,
}

fn count_user_messages(agent_dir: &std::path::Path) -> usize {
    fn visit(dir: &std::path::Path, count: &mut usize) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, count);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("jsonl")
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                *count += text
                    .lines()
                    .filter(|line| line.contains("\"role\":\"user\""))
                    .count();
            }
        }
    }
    let mut count = 0;
    visit(agent_dir, &mut count);
    count
}

fn print_run(settings: &str, prompts: &[&str], responses: &[serde_json::Value]) -> PrintRun {
    let root = tempfile::tempdir().expect("tempdir");
    let work = root.path().join("work");
    for dir in ["work", "agent", "home", "tmp"] {
        std::fs::create_dir_all(root.path().join(dir)).expect("mkdir");
    }
    std::fs::write(root.path().join("agent/settings.json"), settings).expect("settings");
    let script = root.path().join("script.json");
    std::fs::write(
        &script,
        serde_json::json!({
            "models": [{ "id": "faux-1" }],
            "responses": responses,
        })
        .to_string(),
    )
    .expect("script");
    let log = root.path().join("requests.jsonl");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
    command
        .args(["--provider", "faux", "--model", "faux-1", "-p"])
        .args(prompts)
        .current_dir(&work)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", root.path().join("home"))
        .env("TMPDIR", root.path().join("tmp"))
        .env("TZ", "UTC")
        .env("OVO_CODING_AGENT_DIR", root.path().join("agent"))
        .env("OVO_PACKAGE_DIR", "/pi-package")
        .env("OVO_TEST_FAUX_SCRIPT", &script)
        .env("OVO_TEST_FAUX_LOG", &log)
        .env("OVO_TEST_CLOCK_MS", "1767323045678")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = command
        .spawn()
        .expect("spawn ovo")
        .wait_with_output()
        .expect("wait");
    PrintRun {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        exit_code: output.status.code(),
        requests: std::fs::read_to_string(&log).unwrap_or_default(),
        user_messages: count_user_messages(&root.path().join("agent")),
    }
}

/// A successful answer followed by the post-run compaction check failure: the
/// failure replaces the answer on stdout, the plain settings error reaches
/// stderr, exit 1 — matching the pinned upstream print mode, which the
/// reviewer verified behaves the same.
#[test]
fn print_reports_post_run_settings_error_after_the_answer() {
    let run = print_run(
        r#"{"compaction":{"reserveTokens":-1}}"#,
        &["Answer."],
        &[answer("The answer.")],
    );
    assert_eq!(run.stdout, "", "the failure replaces the answer on stdout");
    assert_eq!(
        run.stderr,
        "Invalid compaction.reserveTokens setting: -1. Expected a non-negative safe integer.\n",
        "plain error on stderr"
    );
    assert_eq!(run.exit_code, Some(1), "exit code");
    let dispatches = run.requests.lines().count();
    assert_eq!(
        dispatches, 1,
        "the answer request dispatched once: {}",
        run.requests
    );
}

/// One rejected prompt: empty stdout, the exact error on stderr, exit 1.
#[test]
fn print_invalid_timeout_single_prompt() {
    let run = print_run(
        r#"{"httpIdleTimeoutMs":-1}"#,
        &["Only."],
        &[answer("Never.")],
    );
    assert_eq!(run.stdout, "", "stdout stays empty");
    assert_eq!(
        run.stderr, "Invalid httpIdleTimeoutMs setting: -1\n",
        "exact stderr"
    );
    assert_eq!(run.exit_code, Some(1), "exit code");
}

/// With several prompts the rejected outcome of the first skips the later
/// input: only the first user message reaches the persisted session and the
/// second scripted answer is never consumed. A timeout failure cannot prove
/// this — it is a transcript error whose prompt resolves, so the loop
/// continues; the post-run compaction error rejects the prompt.
#[test]
fn print_invalid_settings_skip_later_prompts() {
    for mode in ["text", "json"] {
        let run = print_run(
            r#"{"compaction":{"reserveTokens":-1}}"#,
            &["--mode", mode, "First.", "Second."],
            &[answer("One."), answer("Two.")],
        );
        if mode == "text" {
            assert_eq!(run.stdout, "", "stdout stays empty");
        } else {
            let records: Vec<serde_json::Value> = run
                .stdout
                .lines()
                .map(|line| serde_json::from_str(line).expect("record"))
                .collect();
            let types: Vec<_> = records
                .iter()
                .map(|event| {
                    event
                        .get("type")
                        .and_then(serde_json::Value::as_str)
                        .expect("type")
                })
                .collect();
            assert_eq!(
                types,
                [
                    "session",
                    "agent_start",
                    "turn_start",
                    "message_start",
                    "message_end",
                    "message_start",
                    "message_end",
                    "message_start",
                    "message_update",
                    "message_update",
                    "message_update",
                    "message_end",
                    "turn_end",
                    "agent_end",
                    "agent_settled"
                ]
            );
            let answer = records
                .iter()
                .rev()
                .find(|record| {
                    record.get("type").and_then(serde_json::Value::as_str) == Some("message_end")
                })
                .expect("assistant");
            assert_eq!(
                answer
                    .pointer("/message/content/0/text")
                    .and_then(serde_json::Value::as_str),
                Some("One.")
            );
        }
        assert_eq!(
            run.stderr,
            "Invalid compaction.reserveTokens setting: -1. Expected a non-negative safe integer.\n"
        );
        assert_eq!(run.exit_code, Some(1), "exit code");
        let dispatches = run.requests.lines().count();
        assert_eq!(
            dispatches, 1,
            "the second prompt never dispatches: {}",
            run.requests
        );
        assert_eq!(
            run.user_messages, 1,
            "only the first user message is persisted"
        );
    }
}
