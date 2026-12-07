//! Design §6.3 first bullet — produce the ovo-written session fixtures pi
//! will continue. Byte-equal against `fixtures/interop/ovo-written/`;
//! `OVO_UPDATE_FIXTURES=1` rewrites them.

#![allow(
    clippy::panic,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::tests_outside_test_module,
    clippy::excessive_nesting,
    clippy::indexing_slicing,
    clippy::needless_pass_by_value,
    clippy::redundant_clone,
    clippy::collapsible_if,
    unused_crate_dependencies,
    reason = "fixture-producing subprocess test"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const T0: i64 = 1_767_323_045_678;
const MODELS: &str = r#"[{"id":"faux-1"},{"id":"faux-think","reasoning":true}]"#;

fn assistant(content: serde_json::Value, stop: &str, error: Option<&str>) -> serde_json::Value {
    let mut message = serde_json::json!({
        "role": "assistant", "content": content,
        "api": "faux", "provider": "faux", "model": "faux-1",
        "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                  "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
        "stopReason": stop, "timestamp": T0,
    });
    if let Some(error) = error {
        message["errorMessage"] = serde_json::Value::String(error.to_owned());
    }
    message
}

fn text_message(text: &str, reasoning: bool) -> serde_json::Value {
    let mut content = Vec::new();
    if reasoning {
        content.push(serde_json::json!({"type": "thinking", "thinking": "thinking about it"}));
    }
    content.push(serde_json::json!({"type": "text", "text": text}));
    assistant(serde_json::Value::Array(content), "stop", None)
}

fn scenario(
    name: &str,
) -> (
    Vec<String>,
    Vec<serde_json::Value>,
    Option<serde_json::Value>,
    &'static str,
) {
    match name {
        "tool-task" => (
            vec![
                "--provider".into(),
                "faux".into(),
                "--model".into(),
                "faux-1".into(),
                "-p".into(),
                "Change world to pi.".into(),
            ],
            vec![
                assistant(
                    serde_json::json!([
                        {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": "greeting.txt"}},
                    ]),
                    "toolUse",
                    None,
                ),
                assistant(
                    serde_json::json!([
                        {"type": "toolCall", "id": "c2", "name": "edit", "arguments": {"path": "greeting.txt", "oldText": "world", "newText": "pi"}},
                    ]),
                    "toolUse",
                    None,
                ),
                assistant(
                    serde_json::json!([
                        {"type": "toolCall", "id": "c3", "name": "bash", "arguments": {"command": "cat greeting.txt"}},
                    ]),
                    "toolUse",
                    None,
                ),
                text_message("Done: hello pi.", false),
            ],
            None,
            "Which file did you edit?",
        ),
        "retry" => (
            vec![
                "--provider".into(),
                "faux".into(),
                "--model".into(),
                "faux-1".into(),
                "-p".into(),
                "Try.".into(),
            ],
            vec![
                assistant(
                    serde_json::json!([]),
                    "error",
                    Some("529 overloaded_error: Overloaded"),
                ),
                text_message("Recovered.", false),
            ],
            None,
            "What did you answer?",
        ),
        "thinking" => (
            vec![
                "--provider".into(),
                "faux".into(),
                "--model".into(),
                "faux-think".into(),
                "--thinking".into(),
                "low".into(),
                "-p".into(),
                "Think.".into(),
            ],
            vec![{
                let mut content = Vec::new();
                content
                    .push(serde_json::json!({"type": "thinking", "thinking": "thinking about it"}));
                content.push(serde_json::json!({"type": "text", "text": "Thought."}));
                assistant(serde_json::Value::Array(content), "stop", None)
            }],
            None,
            "What did you think about?",
        ),
        _ => panic!("unknown scenario"),
    }
}

fn encoded_inner(root: &Path) -> String {
    let cwd = root.to_string_lossy().into_owned();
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
        .collect()
}

fn run_scenario(name: &str) {
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
    let temp = tempfile::Builder::new()
        .prefix("ovo-print-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = temp.path().to_path_buf();
    for dir in ["work", "home", "tmp", "agent"] {
        std::fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    std::fs::write(root.join("work/greeting.txt"), "hello world\n").expect("seed");
    let (argv, responses, _unused, prompt) = scenario(name);
    let script = serde_json::json!({
        "models": serde_json::from_str::<serde_json::Value>(MODELS).expect("models"),
        "responses": responses.clone(),
    });
    std::fs::write(root.join("script.json"), script.to_string()).expect("script");
    let output = Command::new(env!("CARGO_BIN_EXE_ovo"))
        .args(&argv)
        .current_dir(root.join("work"))
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("TZ", "UTC")
        .env("OVO_CODING_AGENT_DIR", root.join("agent"))
        .env("OVO_PACKAGE_DIR", "/pi-package")
        .env("OVO_TEST_FAUX_SCRIPT", root.join("script.json"))
        .env("OVO_TEST_CLOCK_MS", T0.to_string())
        .stdin(Stdio::null())
        .output()
        .expect("run ovo");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // Collect the single session file, normalise the root.
    let mut sessions = Vec::new();
    collect(&root.join("agent"), &mut sessions);
    assert_eq!(sessions.len(), 1, "{name}");
    let root_text = root.to_string_lossy().into_owned();
    let encoded = encoded_inner(&root);
    let mut content = std::fs::read_to_string(&sessions[0]).expect("session");
    content = content
        .replace(&encoded, "$ENCODED_ROOT")
        .replace(&root_text, "$ROOT");
    // Wall-clock fields are not reproducible byte-equal: zero the tool-result
    // timestamps and durations exactly like the vector wall-clock mask.
    let mut normalised = String::new();
    for line in content.lines().filter(|line| !line.is_empty()) {
        let mut json: serde_json::Value = serde_json::from_str(line).expect("line");
        if json["message"]["role"].as_str() == Some("toolResult") {
            if json["message"].get("timestamp").is_some() {
                json["message"]["timestamp"] = serde_json::Value::from(0);
            }
            if json["message"].get("durationMs").is_some() {
                json["message"]["durationMs"] = serde_json::Value::from(0);
            }
            if let Some(details) = json["message"].get_mut("details") {
                if details.get("wall_time_seconds").is_some() {
                    details["wall_time_seconds"] = serde_json::Value::from(0);
                }
            }
        }
        normalised.push_str(&ovo_ai::json::to_string(&json).expect("line json"));
        normalised.push('\n');
    }
    content = normalised;

    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/interop/ovo-written");
    let fixture = fixtures.join(format!("{name}.jsonl"));
    if std::env::var("OVO_UPDATE_FIXTURES").is_ok() {
        std::fs::write(&fixture, &content).expect("rewrite fixture");
    } else {
        let expected = std::fs::read_to_string(&fixture).expect("committed fixture");
        assert_eq!(
            content, expected,
            "{name}: fixture drifted (OVO_UPDATE_FIXTURES=1 to rewrite)"
        );
    }

    // The continuation script + prompt for the pi side.
    let next = fixtures.join(format!("{name}.next.json"));
    let continuation = serde_json::json!({
        "prompt": prompt,
        "models": serde_json::from_str::<serde_json::Value>(MODELS).expect("models"),
        "responses": [responses.last().expect("one response")],
    });
    let continuation_text = format!(
        "{}\n",
        ovo_ai::json::to_string_pretty(&continuation).expect("json")
    );
    if std::env::var("OVO_UPDATE_FIXTURES").is_ok() {
        std::fs::write(&next, &continuation_text).expect("rewrite next");
    } else {
        let expected = std::fs::read_to_string(&next).expect("committed next");
        assert_eq!(continuation_text, expected, "{name}.next.json drifted");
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
fn interop_fixtures() {
    for name in ["tool-task", "retry", "thinking"] {
        run_scenario(name);
    }
}
