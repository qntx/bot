//! Design §6.3 — produce the ovo-written session fixtures pi will continue
//! (byte-equal against `fixtures/interop/ovo-written/`;
//! `OVO_UPDATE_FIXTURES=1` rewrites them), and replay
//! `/// parity: HARNESS-INTEROP`: pi continues ovo's files exactly as ovo
//! does, and ovo continues pi-written files. The `compaction` fixture reuses
//! the `print-threshold-compaction` script (`/// parity: HARNESS-COMPACTION-PRINT`).

#![expect(
    clippy::panic,
    clippy::expect_used,
    clippy::tests_outside_test_module,
    clippy::excessive_nesting,
    clippy::indexing_slicing,
    clippy::needless_pass_by_value,
    clippy::redundant_clone,
    clippy::collapsible_if,
    clippy::too_many_lines,
    clippy::unwrap_in_result,
    clippy::if_not_else,
    reason = "fixture-producing subprocess test"
)]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const T0: i64 = 1_767_323_045_678;
const MODELS: &str = r#"[{"id":"faux-1"},{"id":"faux-think","reasoning":true}]"#;

/// The agent files of the `config` fixture: settings choose the model and
/// thinking level, auth.json holds the key and models.json a command key
/// (the faux provider is registered without its own key).
const CONFIG_AGENT_FILES: [(&str, &str); 3] = [
    (
        "settings.json",
        "{\n  \"defaultProvider\": \"faux\",\n  \"defaultModel\": \"faux-think\",\n  \"defaultThinkingLevel\": \"low\",\n  \"defaultTools\": [\n    \"read\",\n    \"bash\"\n  ]\n}\n",
    ),
    (
        "auth.json",
        "{\n  \"faux\": {\n    \"type\": \"api_key\",\n    \"key\": \"stored-key\"\n  }\n}\n",
    ),
    (
        "models.json",
        "{\n  \"providers\": {\n    \"faux\": {\n      \"apiKey\": \"!printf command-key\"\n    }\n  }\n}\n",
    ),
];

/// Write `agentFiles` (name → text with `$ROOT`) into the root's agent dir.
fn write_agent_files<'a>(root: &Path, files: impl IntoIterator<Item = (&'a str, &'a str)>) {
    let root_text = root.to_string_lossy().into_owned();
    for (name, text) in files {
        std::fs::write(
            root.join("agent").join(name),
            text.replace("$ROOT", &root_text),
        )
        .expect("agent file");
    }
}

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
        "config" => (
            vec!["-p".into(), "Hi.".into()],
            vec![assistant(
                serde_json::json!([{"type": "text", "text": "Hello."}]),
                "stop",
                None,
            )],
            None,
            "Again.",
        ),
        _ => panic!("unknown scenario"),
    }
}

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

fn encoded_inner(root: &Path) -> String {
    let cwd = root.to_string_lossy().into_owned();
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
        .collect()
}

fn run_scenario(name: &str) {
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
    let temp = tempfile::Builder::new()
        .prefix("ovo-print-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    for dir in ["work", "home", "tmp", "agent"] {
        std::fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    let with_config = name == "config";
    let (argv, responses, models, prompt) = if name == "compaction" {
        let case = ovo_testkit::support::vector_cases("vectors/harness/compaction-print.json")
            .into_iter()
            .find(|case| case["name"].as_str() == Some("print-threshold-compaction"))
            .expect("compaction print case");
        let input = &case["input"];
        for (file, text) in input["files"].as_object().expect("files") {
            std::fs::write(root.join("work").join(file), text.as_str().expect("file"))
                .expect("write work file");
        }
        let step1 = &case["expected"]["steps"][0];
        let step2 = &case["expected"]["steps"][1];
        let argv: Vec<String> = step1["argv"]
            .as_array()
            .expect("argv")
            .iter()
            .map(|arg| arg.as_str().expect("arg").to_owned())
            .collect();
        (
            argv,
            step1["responses"].as_array().expect("responses").clone(),
            input["models"].clone(),
            step2["argv"]
                .as_array()
                .expect("argv")
                .last()
                .and_then(|arg| arg.as_str())
                .unwrap_or("What was in b.txt?")
                .to_owned(),
        )
    } else {
        std::fs::write(root.join("work/greeting.txt"), "hello world\n").expect("seed");
        if with_config {
            write_agent_files(&root, CONFIG_AGENT_FILES);
        }
        let (argv, responses, _unused, prompt) = scenario(name);
        (
            argv,
            responses,
            serde_json::from_str::<serde_json::Value>(MODELS).expect("models"),
            prompt.to_owned(),
        )
    };
    let script = serde_json::json!({
        "models": models,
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
        .envs(with_config.then_some(("OVO_TEST_FAUX_API_KEY", "")))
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
    let continuation_responses = if name == "compaction" {
        let case = ovo_testkit::support::vector_cases("vectors/harness/compaction-print.json")
            .into_iter()
            .find(|case| case["name"].as_str() == Some("print-threshold-compaction"))
            .expect("compaction print case");
        case["expected"]["steps"][1]["responses"]
            .as_array()
            .expect("responses")
            .clone()
    } else {
        vec![responses.last().expect("one response").clone()]
    };
    let mut continuation = serde_json::json!({
        "prompt": prompt,
        "models": models,
        "responses": continuation_responses,
    });
    if with_config {
        continuation["agentFiles"] = CONFIG_AGENT_FILES
            .iter()
            .map(|(file, text)| ((*file).to_owned(), serde_json::Value::from(*text)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        continuation["fauxApiKey"] = serde_json::Value::Null;
    }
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
    for name in ["tool-task", "retry", "thinking", "config", "compaction"] {
        run_scenario(name);
    }
}

/// The wall-clock mask (design §5), same shape as the print replay.
fn mask_clock(value: &mut serde_json::Value, inside_masked_message: bool) {
    match value {
        serde_json::Value::Object(map) => {
            let role = map
                .get("role")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let stop = map
                .get("stopReason")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let message_masked = inside_masked_message
                || role == "toolResult"
                || (role == "assistant" && (stop == "aborted" || stop == "error"))
                || (role == "system" && !map.contains_key("sections"));
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                if (key == "durationMs" || key == "wall_time_seconds") && map[&key].is_number() {
                    map.insert(key.clone(), serde_json::Value::from(0));
                    continue;
                }
                if key == "timestamp" && message_masked && map[&key].is_number() {
                    map.insert(key.clone(), serde_json::Value::from(0));
                    continue;
                }
                if let Some(child) = map.get_mut(&key) {
                    mask_clock(child, message_masked);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                mask_clock(item, inside_masked_message);
            }
        }
        _ => {}
    }
}

fn normalize_strings(value: &mut serde_json::Value, root: &Path, encoded_root: &str) {
    let root_string = root.to_string_lossy().into_owned();
    match value {
        serde_json::Value::String(text) => {
            *text = text
                .replace(encoded_root, "$ENCODED_ROOT")
                .replace(&root_string, "$ROOT");
        }
        serde_json::Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                let new_key = key
                    .replace(encoded_root, "$ENCODED_ROOT")
                    .replace(&root_string, "$ROOT");
                if let Some(mut child) = map.shift_remove(&key) {
                    normalize_strings(&mut child, root, encoded_root);
                    map.insert(new_key, child);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                normalize_strings(item, root, encoded_root);
            }
        }
        _ => {}
    }
}

fn fresh_root() -> (tempfile::TempDir, PathBuf) {
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
    // `ovo-interop-` exactly as generate-harness.ts interopCases: faux
    // prompt-token usage is sensitive to the cwd length inside the system
    // prompt even though paths are normalised to `$ROOT` afterwards.
    let temp = tempfile::Builder::new()
        .prefix("ovo-interop-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    for dir in ["work", "home", "tmp", "agent"] {
        std::fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    std::fs::write(root.join("work/greeting.txt"), "hello pi\n").expect("seed");
    (temp, root)
}

fn session_path(root: &Path, name: &str) -> PathBuf {
    root.join("agent")
        .join("sessions")
        .join(format!("--{}-work--", encoded_inner(root)))
        .join(format!("{name}.jsonl"))
}

fn write_lines(path: &Path, lines: &[serde_json::Value]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir sessions");
    }
    let mut content = String::new();
    for line in lines {
        content.push_str(&ovo_ai::json::to_string(line).expect("line json"));
        content.push('\n');
    }
    std::fs::write(path, content).expect("write session");
}

fn run_ovo(
    root: &Path,
    argv: &[String],
    script: &serde_json::Value,
    t0: i64,
    faux_key: Option<&str>,
) -> (String, String, Option<i32>, Vec<serde_json::Value>) {
    let script_path = root.join("script.json");
    let log = root.join("requests.jsonl");
    std::fs::write(&script_path, script.to_string()).expect("script");
    drop(std::fs::remove_file(&log));
    let output = Command::new(env!("CARGO_BIN_EXE_ovo"))
        .args(argv)
        .current_dir(root.join("work"))
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("TZ", "UTC")
        .env("OVO_CODING_AGENT_DIR", root.join("agent"))
        .env("OVO_PACKAGE_DIR", "/pi-package")
        .env("OVO_TEST_FAUX_SCRIPT", &script_path)
        .env("OVO_TEST_FAUX_LOG", &log)
        .env("OVO_TEST_CLOCK_MS", t0.to_string())
        .envs(faux_key.map(|key| ("OVO_TEST_FAUX_API_KEY", key)))
        .envs(faux_key.map(|_| ("OVO_TEST_FAUX_LOG_API_KEY", "1")))
        .stdin(Stdio::null())
        .output()
        .expect("run ovo");
    let requests: Vec<serde_json::Value> = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("request json"))
        .collect();
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
        requests,
    )
}

fn collect_sessions(root: &Path) -> serde_json::Map<String, serde_json::Value> {
    let mut out = serde_json::Map::new();
    let mut stack = vec![root.join("agent")];
    while let Some(dir) = stack.pop() {
        if let Ok(read) = std::fs::read_dir(&dir) {
            for entry in read.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "jsonl") {
                    let relative = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .into_owned();
                    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&path)
                        .expect("session file")
                        .lines()
                        .filter(|line| !line.is_empty())
                        .map(|line| serde_json::from_str(line).expect("line json"))
                        .collect();
                    out.insert(relative, serde_json::Value::Array(lines));
                }
            }
        }
    }
    out
}

fn masked(value: &serde_json::Value) -> serde_json::Value {
    let mut clone = value.clone();
    mask_clock(&mut clone, false);
    clone
}

fn substitute_placeholders(value: &mut serde_json::Value, root: &str, encoded: &str) {
    match value {
        serde_json::Value::String(text) => {
            *text = text
                .replace("$ENCODED_ROOT", encoded)
                .replace("$ROOT", root);
        }
        serde_json::Value::Object(map) => {
            for child in map.values_mut() {
                substitute_placeholders(child, root, encoded);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                substitute_placeholders(item, root, encoded);
            }
        }
        _ => {}
    }
}

fn interop_case(case: &serde_json::Value) -> Result<(), String> {
    let name = case["name"].as_str().expect("name").to_owned();
    let input = &case["input"];
    let expected = &case["expected"];
    let t0 = input["t0"].as_i64().expect("t0");
    let next = &input["next"];
    let continuation = &expected["continuation"];
    let mut diffs: Vec<String> = Vec::new();

    // Step 0: materialise the ovo-written fixture in a fresh root.
    let (_temp, root) = fresh_root();
    let fixture_text = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(input["fixture"].as_str().expect("fixture")),
    )
    .expect("fixture file");
    let root_text = root.to_string_lossy().into_owned();
    let encoded = encoded_inner(&root);
    let materialised = fixture_text
        .replace("$ENCODED_ROOT", &encoded)
        .replace("$ROOT", &root_text);
    let session_file = session_path(&root, &name);
    if let Some(parent) = session_file.parent() {
        std::fs::create_dir_all(parent).expect("mkdir sessions");
    }
    std::fs::write(&session_file, &materialised).expect("materialise");

    // (a) ovo_session reads the fixture into pi's exact context.
    let store = ovo_session::SessionStore::new(
        root.join("agent"),
        std::sync::Arc::new(ovo_session::SystemSources),
    );
    let manager = store
        .open(&session_file, ovo_session::OpenOptions::default())
        .expect("open session");
    let context = manager.session().build_session_context();
    let actual_messages = serde_json::Value::Array(
        context
            .messages
            .iter()
            .map(|m| serde_json::Value::Object(m.as_map().clone()))
            .collect(),
    );
    let mut actual_messages_normalised = actual_messages;
    normalize_strings(&mut actual_messages_normalised, &root, &encoded);
    common::compare(
        &format!("{name}.piContext.messages"),
        &masked(&actual_messages_normalised),
        &masked(&expected["piContext"]["messages"]),
        &mut diffs,
    );
    let actual_thinking = serde_json::Value::String(context.thinking_level.clone());
    common::compare(
        &format!("{name}.piContext.thinkingLevel"),
        &actual_thinking,
        &expected["piContext"]["thinkingLevel"],
        &mut diffs,
    );
    let actual_model = context.model.as_ref().map_or(
        serde_json::Value::Null,
        |m| serde_json::json!({"provider": m.provider, "modelId": m.model_id}),
    );
    common::compare(
        &format!("{name}.piContext.model"),
        &actual_model,
        &expected["piContext"]["model"],
        &mut diffs,
    );
    let actual_leaf = manager
        .session()
        .leaf_id()
        .map_or(serde_json::Value::Null, |id| {
            serde_json::Value::String(id.to_owned())
        });
    common::compare(
        &format!("{name}.leafId"),
        &actual_leaf,
        &expected["leafId"],
        &mut diffs,
    );

    // Fixtures written with configuration files continue with the same
    // files; `fauxApiKey` null registers the faux provider without a key.
    let agent_files: Vec<(String, String)> =
        next["agentFiles"]
            .as_object()
            .map_or_else(Vec::new, |files| {
                files
                    .iter()
                    .map(|(file, text)| {
                        (file.clone(), text.as_str().unwrap_or_default().to_owned())
                    })
                    .collect()
            });
    let faux_key = next
        .get("agentFiles")
        .map(|_| next["fauxApiKey"].as_str().unwrap_or_default().to_owned());
    write_agent_files(
        &root,
        agent_files
            .iter()
            .map(|(file, text)| (file.as_str(), text.as_str())),
    );

    // (b) ovo continues its own file exactly as pi does.
    let script = serde_json::json!({"models": next["models"], "responses": next["responses"]});
    let argv: Vec<String> = continuation["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| arg.as_str().expect("arg").to_owned())
        .collect();
    let (stdout, stderr, exit_code, requests) =
        run_ovo(&root, &argv, &script, t0, faux_key.as_deref());
    common::compare(
        &format!("{name}.continuation.stdout"),
        &serde_json::Value::String(stdout.replace(&root_text, "$ROOT")),
        &continuation["stdout"],
        &mut diffs,
    );
    common::compare(
        &format!("{name}.continuation.stderr"),
        &serde_json::Value::String(stderr.replace(&root_text, "$ROOT")),
        &continuation["stderr"],
        &mut diffs,
    );
    common::compare(
        &format!("{name}.continuation.exitCode"),
        &serde_json::json!(exit_code),
        &continuation["exitCode"],
        &mut diffs,
    );
    let mut actual_requests = serde_json::Value::Array(requests);
    normalize_strings(&mut actual_requests, &root, &encoded);
    common::compare(
        &format!("{name}.continuation.requests"),
        &masked(&actual_requests),
        &masked(&continuation["requests"]),
        &mut diffs,
    );
    let mut actual_sessions = serde_json::Value::Object(collect_sessions(&root));
    normalize_strings(&mut actual_sessions, &root, &encoded);
    common::compare(
        &format!("{name}.continuation.sessions"),
        &masked(&actual_sessions),
        &masked(&continuation["sessions"]),
        &mut diffs,
    );

    // (c) ovo continues pi's resulting session.
    let (_temp2, root2) = fresh_root();
    let encoded2 = encoded_inner(&root2);
    let sessions_obj = continuation["sessions"].as_object().expect("sessions");
    let mut written: Vec<(PathBuf, usize)> = Vec::new();
    for (key, lines) in sessions_obj {
        let relative = key
            .replace("$ENCODED_ROOT", &encoded2)
            .replace("$ROOT", root2.to_string_lossy().as_ref());
        let path = root2.join(&relative);
        let root2_text = root2.to_string_lossy().into_owned();
        let mut substituted = lines.clone();
        substitute_placeholders(&mut substituted, &root2_text, &encoded2);
        write_lines(&path, substituted.as_array().expect("lines"));
        written.push((path, substituted.as_array().expect("lines").len()));
    }
    let reply: serde_json::Value = serde_json::from_str(
        &ovo_ai::json::to_string(&serde_json::json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "One more answer."}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "stop", "timestamp": T0,
        }))
        .expect("reply"),
    )
    .expect("reply value");
    let script2 = serde_json::json!({
        "models": next["models"],
        "responses": [reply],
    });
    let argv2 = vec![
        "--continue".to_owned(),
        "-p".to_owned(),
        "One more.".to_owned(),
    ];
    write_agent_files(
        &root2,
        agent_files
            .iter()
            .map(|(file, text)| (file.as_str(), text.as_str())),
    );
    let (_stdout2, stderr2, exit2, _req2) =
        run_ovo(&root2, &argv2, &script2, t0, faux_key.as_deref());
    if exit2 != Some(0) {
        diffs.push(format!(
            "{name}.pi-session exit: actual {exit2:?} stderr {stderr2}"
        ));
    } else {
        for (path, before) in written {
            let lines: Vec<serde_json::Value> = std::fs::read_to_string(&path)
                .expect("continued file")
                .lines()
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_str(line).expect("line json"))
                .collect();
            if lines.len() != before + 2 {
                let extra: Vec<String> = lines[before..]
                    .iter()
                    .map(|l| {
                        format!(
                            "{}:{}",
                            l["type"].as_str().unwrap_or("?"),
                            l["message"]["role"].as_str().unwrap_or("-")
                        )
                    })
                    .collect();
                diffs.push(format!(
                    "{name}.pi-session entries: actual {} expected {} extra {extra:?}",
                    lines.len(),
                    before + 2
                ));
            } else {
                let user = &lines[lines.len() - 2];
                let assistant = &lines[lines.len() - 1];
                if user["type"].as_str() != Some("message")
                    || user["message"]["role"].as_str() != Some("user")
                {
                    diffs.push(format!("{name}.pi-session: missing user entry"));
                }
                if assistant["type"].as_str() != Some("message")
                    || assistant["message"]["role"].as_str() != Some("assistant")
                {
                    diffs.push(format!("{name}.pi-session: missing assistant entry"));
                }
            }
        }
    }

    if diffs.is_empty() {
        Ok(())
    } else {
        Err(diffs.join("\n"))
    }
}

#[test]
fn interop_pi_continuation() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/interop.json");
    let mut failures = Vec::new();
    for case in &cases {
        if let Err(failure) = interop_case(case) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn interop_requires_null_field_presence() {
    let base = ovo_testkit::support::vector_cases("vectors/harness/interop.json")
        .into_iter()
        .find(|case| case["name"].as_str() == Some("thinking"))
        .expect("thinking case");
    let session_key = base["expected"]["continuation"]["sessions"]
        .as_object()
        .expect("sessions")
        .keys()
        .next()
        .expect("session key")
        .clone();
    let lines = base["expected"]["continuation"]["sessions"][&session_key]
        .as_array()
        .expect("session lines");
    assert!(
        lines[0].get("parentId").is_none(),
        "header must omit parentId"
    );
    assert_eq!(
        lines[1].get("parentId"),
        Some(&serde_json::Value::Null),
        "first entry must carry parentId: null"
    );

    let mut dropped_parent = base.clone();
    dropped_parent["expected"]["continuation"]["sessions"][&session_key][0]
        .as_object_mut()
        .expect("header object")
        .insert("parentId".to_owned(), serde_json::Value::Null);
    let dropped_err = interop_case(&dropped_parent).expect_err("must reject missing parentId");
    assert!(
        dropped_err.contains("continuation.sessions")
            && dropped_err.contains(".parentId: missing field"),
        "unexpected error for missing parentId: {dropped_err}"
    );

    let mut extra_null = base;
    extra_null["expected"]["continuation"]["sessions"][&session_key][1]
        .as_object_mut()
        .expect("entry object")
        .shift_remove("parentId");
    let extra_err = interop_case(&extra_null).expect_err("must reject unexpected null parentId");
    assert!(
        extra_err.contains("continuation.sessions")
            && extra_err.contains(".parentId: unexpected field"),
        "unexpected error for extra null field: {extra_err}"
    );
}
