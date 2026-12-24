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
}

fn print_run(settings: &str, prompts: &[&str], responses: &[serde_json::Value]) -> PrintRun {
    let root = tempfile::tempdir().expect("tempdir");
    let work = root.path().join("work");
    for dir in ["work/.ovo", "agent", "home", "tmp"] {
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
    }
}

/// A successful answer followed by the post-run compaction check failure: the
/// answer reaches stdout, the plain settings error reaches stderr, exit 1.
#[test]
#[ignore = "post-run compaction errors do not reach print-mode outcome yet; see pull request"]
fn print_reports_post_run_settings_error_after_the_answer() {
    let run = print_run(
        r#"{"compaction":{"reserveTokens":-1}}"#,
        &["Answer."],
        &[answer("The answer.")],
    );
    assert_eq!(run.stdout, "The answer.\n", "answer on stdout");
    assert_eq!(
        run.stderr,
        "Invalid compaction.reserveTokens setting: -1. Expected a non-negative safe integer.\n",
        "plain error on stderr"
    );
    assert_eq!(run.exit_code, Some(1), "exit code");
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

/// With several prompts the failure of the first skips the later input: the
/// second scripted answer is never consumed.
#[test]
fn print_invalid_settings_skip_later_prompts() {
    let run = print_run(
        r#"{"httpIdleTimeoutMs":-1}"#,
        &["First.", "Second."],
        &[answer("One."), answer("Two.")],
    );
    assert_eq!(run.stdout, "", "stdout stays empty");
    assert_eq!(
        run.stderr, "Invalid httpIdleTimeoutMs setting: -1\n",
        "exactly one error: the second prompt never runs"
    );
    assert_eq!(run.exit_code, Some(1), "exit code");
    assert!(
        run.requests.is_empty(),
        "no prompt dispatches: {}",
        run.requests
    );
}
