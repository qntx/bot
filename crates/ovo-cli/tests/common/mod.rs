//! `/// parity: HARNESS-PRINT`, `/// parity: JSON-EVENTS` and
//! `/// parity: JSON-MODE` — replay the upstream print-mode vectors against
//! the compiled `ovo` binary.

#![allow(
    dead_code,
    unreachable_pub,
    reason = "each integration test binary compiles this module separately and uses a different subset"
)]
#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::excessive_nesting,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::unwrap_in_result,
    clippy::shadow_unrelated,
    clippy::needless_return,
    clippy::needless_collect,
    clippy::disallowed_methods,
    reason = "the vector replay orchestrates subprocesses against frozen shapes"
)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

/// `scenarioRoot` in generate-harness.ts: the scenario root is exactly 128
/// characters long on every machine (a padding directory inside the mkdtemp
/// dir), because faux prompt-token usage counts the cwd characters inside
/// the system prompt. The count is upstream's `String.prototype.length` —
/// UTF-16 code units, not bytes — so non-ASCII tempdir paths pad short when
/// measured in bytes.
pub fn padded_root(temp: &Path) -> PathBuf {
    let dir_len = ovo_ai::text::js_len(&temp.to_string_lossy());
    let padding = 128usize
        .checked_sub(dir_len + 1)
        .filter(|p| *p >= 1)
        .expect("scenario root base is too long for 128 UTF-16 units");
    let root = temp.join("r".repeat(padding));
    std::fs::create_dir(&root).expect("padding dir");
    root
}

fn is_duration_owner(map: &serde_json::Map<String, Value>) -> bool {
    matches!(
        map.get("role").and_then(Value::as_str),
        Some("assistant" | "toolResult")
    ) || map.get("type").and_then(Value::as_str) == Some("tool_execution_end")
}

fn tool_args_key(map: &serde_json::Map<String, Value>) -> Option<&'static str> {
    match map.get("type").and_then(Value::as_str) {
        Some("toolCall") => Some("arguments"),
        Some("tool_execution_start" | "tool_execution_update") => Some("args"),
        _ => None,
    }
}

/// The wall-clock mask (design §5): numeric `durationMs` zeroed only on
/// timing owners (`assistant`/`toolResult` messages and `tool_execution_end`),
/// numeric `wall_time_seconds` zeroed only inside `structuredContent`, and
/// numeric `timestamp` zeroed only inside toolResult messages, error/aborted
/// assistants, and declaration-only system messages. Tool call `arguments` /
/// `args` are never altered.
pub fn mask(value: &mut Value, inside_masked_message: bool) {
    mask_inner(value, None, inside_masked_message, false);
}

fn mask_inner(
    value: &mut Value,
    parent_key: Option<&str>,
    inside_masked_message: bool,
    in_tool_args: bool,
) {
    if in_tool_args {
        return;
    }
    match value {
        Value::Object(map) => {
            let role = map.get("role").and_then(Value::as_str).unwrap_or("");
            let stop = map.get("stopReason").and_then(Value::as_str).unwrap_or("");
            let message_masked = inside_masked_message
                || role == "toolResult"
                || (role == "assistant" && (stop == "aborted" || stop == "error"))
                || (role == "system" && !map.contains_key("sections"));
            let duration_owner = is_duration_owner(map);
            let wall_time_owner = parent_key == Some("structuredContent");
            let args_key = tool_args_key(map);
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                let child_in_args = args_key == Some(key.as_str());
                if ((duration_owner && key == "durationMs")
                    || (wall_time_owner && key == "wall_time_seconds"))
                    && map[&key].is_number()
                {
                    map.insert(key.clone(), Value::from(0));
                    continue;
                }
                if key == "timestamp" && message_masked && map[&key].is_number() {
                    map.insert(key.clone(), Value::from(0));
                    continue;
                }
                if let Some(child) = map.get_mut(&key) {
                    mask_inner(child, Some(key.as_str()), message_masked, child_in_args);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                mask_inner(item, parent_key, inside_masked_message, false);
            }
        }
        _ => {}
    }
}

/// durationMs presence is itself wall-clock dependent (lazy.ts L71 stamps
/// the message before event-stream.ts L98 creates the stream clock whose
/// L127 gate decides whether durationMs is written): when the expected side
/// carries a numeric durationMs on a real timing owner and the actual side
/// omits it, insert the value the mask will zero anyway. The asymmetric
/// direction (actual numeric, expected absent) stays a mismatch.
pub fn align_duration_presence(actual: &mut Value, expected: &Value) {
    align_duration_presence_inner(actual, expected, false);
}

fn align_duration_presence_inner(actual: &mut Value, expected: &Value, in_tool_args: bool) {
    if in_tool_args {
        return;
    }
    match (actual, expected) {
        (Value::Object(actual_map), Value::Object(expected_map)) => {
            if is_duration_owner(expected_map)
                && is_duration_owner(actual_map)
                && expected_map.get("durationMs").is_some_and(Value::is_number)
                && !actual_map.contains_key("durationMs")
            {
                actual_map.insert(String::from("durationMs"), Value::from(0));
            }
            let args_key = tool_args_key(actual_map);
            let expected_args_key = tool_args_key(expected_map);
            for (key, actual_child) in actual_map.iter_mut() {
                if let Some(expected_child) = expected_map.get(key) {
                    align_duration_presence_inner(
                        actual_child,
                        expected_child,
                        args_key == Some(key.as_str()) || expected_args_key == Some(key.as_str()),
                    );
                }
            }
        }
        (Value::Array(actual_items), Value::Array(expected_items)) => {
            for (actual_child, expected_child) in actual_items.iter_mut().zip(expected_items.iter())
            {
                align_duration_presence_inner(actual_child, expected_child, false);
            }
        }
        _ => {}
    }
}

pub fn normalize_root(value: &mut Value, root: &Path, encoded_root: &str) {
    let root_string = root.to_string_lossy().into_owned();
    match value {
        Value::String(text) => {
            *text = text
                .replace(encoded_root, "$ENCODED_ROOT")
                .replace(&root_string, "$ROOT");
        }
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                let new_key = key
                    .replace(encoded_root, "$ENCODED_ROOT")
                    .replace(&root_string, "$ROOT");
                if let Some(mut child) = map.shift_remove(&key) {
                    normalize_root(&mut child, root, encoded_root);
                    map.insert(new_key, child);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                normalize_root(item, root, encoded_root);
            }
        }
        _ => {}
    }
}

pub fn encoded_cwd(root: &Path) -> String {
    // `--` + cwd with every non-alphanumeric replaced by `-` + `--`; the
    // session dir encoding (ovo-session paths.ts).
    let cwd = root.to_string_lossy().into_owned();
    let stripped = cwd.trim_prefix('/');
    let out: String = stripped
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    out
}

pub fn collect_jsonl(dir: &Path, root: &Path, out: &mut serde_json::Map<String, Value>) {
    if !dir.exists() {
        return;
    }
    let mut entries: Vec<PathBuf> = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        if let Ok(read) = std::fs::read_dir(&current) {
            for entry in read.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "jsonl") {
                    entries.push(path);
                }
            }
        }
    }
    entries.sort();
    for path in entries {
        let relative = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .expect("session file")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("line json"))
            .collect();
        out.insert(relative, Value::Array(lines));
    }
}

pub fn compare(path: &str, actual: &Value, expected: &Value, diffs: &mut Vec<String>) {
    if actual == expected {
        return;
    }
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            for key in e
                .keys()
                .chain(a.keys())
                .collect::<std::collections::BTreeSet<_>>()
            {
                match (a.get(key), e.get(key)) {
                    (Some(actual), Some(expected)) => {
                        compare(&format!("{path}.{key}"), actual, expected, diffs);
                    }
                    (Some(_), None) => diffs.push(format!("{path}.{key}: unexpected field")),
                    _ => diffs.push(format!("{path}.{key}: missing field")),
                }
            }
        }
        (Value::Array(a), Value::Array(e)) => {
            for (i, (x, y)) in a.iter().zip(e).enumerate() {
                compare(&format!("{path}[{i}]"), x, y, diffs);
            }
            if a.len() != e.len() {
                diffs.push(format!(
                    "{path}: actual array length {} expected {}",
                    a.len(),
                    e.len()
                ));
            }
            if diffs.len() > 5 {
                return;
            }
        }
        _ => {
            diffs.push(format!(
                "{path}: actual {} expected {}",
                short(actual),
                short(expected)
            ));
        }
    }
}

pub fn short(value: &Value) -> String {
    let text = value.to_string();
    if text.len() > 220 {
        format!("{}…", &text[..220])
    } else {
        text
    }
}

/// Compare JSON-mode stdout as one JSON value per LF-terminated record.
///
/// The wire framing itself is byte-checked (no missing, empty or extra
/// lines); every record is then compared by value because object key order
/// follows upstream assignment order (class `key-order`). Durations and
/// wall-clock-dependent timestamps receive the same masks as session files.
pub fn compare_json_stdout(
    path: &str,
    actual: &str,
    expected: &str,
    root: &Path,
    encoded_root: &str,
    failures: &mut Vec<String>,
) {
    for (side, text) in [("actual", actual), ("expected", expected)] {
        if text.contains('\r') {
            failures.push(format!("{path}.{side}: raw CR in stdout"));
        }
        if !text.is_empty() && !text.ends_with('\n') {
            failures.push(format!("{path}.{side}: stdout does not end in LF"));
        }
        if text.lines().any(str::is_empty) {
            failures.push(format!("{path}.{side}: empty stdout record"));
        }
    }
    let parse = |text: &str| -> Vec<Value> {
        text.lines()
            .map(|line| serde_json::from_str(line).expect("valid JSON stdout record"))
            .collect()
    };
    let mut actual_lines = Value::Array(parse(actual));
    let mut expected_lines = Value::Array(parse(expected));
    normalize_root(&mut actual_lines, root, encoded_root);
    align_duration_presence(&mut actual_lines, &expected_lines);
    mask(&mut actual_lines, false);
    mask(&mut expected_lines, false);
    compare(path, &actual_lines, &expected_lines, failures);
}

pub fn run_case(case: &Value) -> Result<(), String> {
    let name = case["name"].as_str().expect("name").to_owned();
    let input = &case["input"];
    // Upstream's generator root is `realpathSync(mkdtempSync(join(realpathSync(tmpdir()),
    // "ovo-print-")))`: the cwd string is inside the system prompt, so faux
    // prompt-token usage is sensitive to this exact path length even though
    // paths are normalised to `$ROOT` afterwards.
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
    let temp = tempfile::Builder::new()
        .prefix("ovo-print-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    let work = root.join("work");
    for dir in ["work", "agent", "home", "tmp", "custom"] {
        std::fs::create_dir_all(root.join(dir)).expect("mkdir");
    }
    if let Some(files) = input["files"].as_object() {
        for (file, content) in files {
            std::fs::write(work.join(file), content.as_str().expect("file text")).expect("write");
        }
    }
    if let Some(files) = input["binaryFiles"].as_object() {
        for (file, content) in files {
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(content.as_str().expect("base64"))
                .expect("decode");
            std::fs::write(work.join(file), bytes).expect("write");
        }
    }
    let t0 = input["t0"].as_i64().expect("t0");
    let package_dir = input["packageDir"].as_str().expect("packageDir");
    let models = &input["models"];
    let encoded = encoded_cwd(&root);

    let mut session: Option<PathBuf> = None;
    let mut failures: Vec<String> = Vec::new();
    for (index, step) in case["expected"]["steps"]
        .as_array()
        .expect("steps")
        .iter()
        .enumerate()
    {
        let script = root.join("script.json");
        let log = root.join("requests.jsonl");
        std::fs::write(
            &script,
            serde_json::json!({"models": models, "responses": step["responses"]}).to_string(),
        )
        .expect("script");
        drop(std::fs::remove_file(&log));
        drop(std::fs::remove_file(work.join("started.txt")));
        let argv: Vec<String> = step["argv"]
            .as_array()
            .expect("argv")
            .iter()
            .map(|arg| {
                arg.as_str()
                    .expect("arg")
                    .replace("$ROOT", &root.to_string_lossy())
                    .replace(
                        "$SESSION",
                        &session
                            .as_ref()
                            .map_or(String::new(), |p| p.to_string_lossy().into_owned()),
                    )
            })
            .collect();
        let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
        command
            .args(&argv)
            .current_dir(&work)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", root.join("home"))
            .env("TMPDIR", root.join("tmp"))
            .env("TZ", "UTC")
            .env("OVO_CODING_AGENT_DIR", root.join("agent"))
            .env("OVO_PACKAGE_DIR", package_dir)
            .env("OVO_TEST_FAUX_SCRIPT", &script)
            .env("OVO_TEST_FAUX_LOG", &log)
            .env(
                "OVO_TEST_CLOCK_MS",
                (t0 + 1000 * i64::try_from(index).unwrap_or(0)).to_string(),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn ovo");
        let mut stdin = child.stdin.take().expect("stdin");
        let stdin_text = step["stdin"].as_str().unwrap_or("").to_owned();
        let writer = std::thread::spawn(move || {
            drop(stdin.write_all(stdin_text.as_bytes()));
        });
        if let Some(signal) = step["signal"].as_object() {
            let marker = work.join("started.txt");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !marker.exists() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            std::thread::sleep(std::time::Duration::from_millis(
                signal["delayMs"].as_u64().unwrap_or(0),
            ));
            let sig = signal["name"].as_str().expect("signal name");
            drop(
                Command::new("kill")
                    .args(["-s", sig, &child.id().to_string()])
                    .status(),
            );
        }
        let output = child.wait_with_output().expect("wait");
        drop(writer.join());
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let exit_code = output.status.code();

        // commandSurvived: does the tool's process group outlive the binary?
        // `tool.pid` holds the shell pid, which is also the tool's process
        // group id (the bash tool starts every command in a group of its
        // own). The file is deleted before the work-file snapshot. The group's
        // live (non-zombie) members are polled until none remain or a
        // deadline far beyond any teardown latency, so machine load cannot
        // turn "killed" into "survived"; a surviving group is SIGKILLed.
        let mut survived = false;
        let mut survivor_detail = String::new();
        if step["signal"].is_object() {
            let pid_file = work.join("tool.pid");
            let pid_text = std::fs::read_to_string(&pid_file).unwrap_or_default();
            drop(std::fs::remove_file(&pid_file));
            let group: i64 = pid_text.trim().parse().unwrap_or(0);
            if group > 0 {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                let mut members = live_group_members(group);
                while !members.is_empty() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    members = live_group_members(group);
                }
                survived = !members.is_empty();
                if survived {
                    survivor_detail = members.join("; ");
                    drop(
                        Command::new("kill")
                            .args(["-KILL", &format!("-{group}")])
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status(),
                    );
                }
            }
        }

        let json_mode = matches!(input["acceptance"].as_str(), Some("events" | "mode"));
        let json_sigint = name == "json-mode-sigint";
        if json_mode {
            compare_json_stdout(
                &format!("{name}[{index}].stdout"),
                &stdout,
                step["stdout"].as_str().unwrap_or(""),
                &root,
                &encoded,
                &mut failures,
            );
        }
        let actual = if json_mode {
            serde_json::json!({
                "stderr": stderr.replace(root.to_string_lossy().as_ref(), "$ROOT"),
                "exitCode": exit_code,
            })
        } else {
            serde_json::json!({
                "stdout": stdout.replace(root.to_string_lossy().as_ref(), "$ROOT"),
                "stderr": stderr.replace(root.to_string_lossy().as_ref(), "$ROOT"),
                "exitCode": exit_code,
            })
        };
        // Deliberate differences (design §6.1), each its own parity class.
        let mut expected = if name == "print-sigint-mid-tool" {
            serde_json::json!({
                "stdout": "",
                "stderr": "This operation was aborted\n",
                "exitCode": 130,
            })
        } else if json_mode {
            serde_json::json!({
                "stderr": step["stderr"],
                "exitCode": if json_sigint { Value::from(130) } else { step["exitCode"].clone() },
            })
        } else {
            serde_json::json!({
                "stdout": step["stdout"],
                "stderr": step["stderr"],
                "exitCode": step["exitCode"],
            })
        };
        if name == "print-version" {
            expected["stdout"] = Value::String(format!("{}\n", env!("CARGO_PKG_VERSION")));
        }
        compare(
            &format!("{name}[{index}].outcome"),
            &actual,
            &expected,
            &mut failures,
        );

        if step.get("commandSurvived").is_some_and(|v| !v.is_null()) || step["signal"].is_object() {
            let expected_survived = if name == "print-sigint-mid-tool" || json_sigint {
                false
            } else {
                step["commandSurvived"].as_bool().unwrap_or(false)
            };
            if survived != expected_survived {
                failures.push(format!(
                    "{name}[{index}].commandSurvived: actual {survived} expected {expected_survived} live: {survivor_detail}"
                ));
            }
        }

        // Requests log.
        let requests: Vec<Value> = std::fs::read_to_string(&log)
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("request json"))
            .collect();
        let mut actual_requests = Value::Array(requests);
        let mut expected_requests = step["requests"].clone();
        normalize_root(&mut actual_requests, &root, &encoded);
        align_duration_presence(&mut actual_requests, &expected_requests);
        mask(&mut actual_requests, false);
        mask(&mut expected_requests, false);
        compare(
            &format!("{name}[{index}].requests"),
            &actual_requests,
            &expected_requests,
            &mut failures,
        );

        // Sessions.
        let mut sessions = serde_json::Map::new();
        collect_jsonl(&root.join("agent"), &root, &mut sessions);
        collect_jsonl(&root.join("custom"), &root, &mut sessions);
        let mut actual_sessions = Value::Object(sessions);
        let mut expected_sessions = if name == "print-sigint-mid-tool" || json_sigint {
            // `sigint-handled` (design §6.1): upstream dies by SIGINT and its
            // session ends after the assistant tool call; ovo handles SIGINT
            // like SIGTERM, so its session ends as upstream's abort leaves it —
            // the corresponding SIGTERM expectation.
            let cases = if json_sigint {
                ovo_testkit::support::vector_cases("vectors/harness/json.json")
            } else {
                ovo_testkit::support::vector_cases("vectors/harness/print.json")
            };
            let sigterm_name = if json_sigint {
                "json-events-abort-sigterm"
            } else {
                "print-sigterm-mid-tool"
            };
            let sigterm = cases
                .iter()
                .find(|case| case["name"].as_str() == Some(sigterm_name))
                .expect("sigterm case");
            sigterm["expected"]["steps"][index]["sessions"].clone()
        } else {
            step["sessions"].clone()
        };
        normalize_root(&mut actual_sessions, &root, &encoded);
        align_duration_presence(&mut actual_sessions, &expected_sessions);
        mask(&mut actual_sessions, false);
        mask(&mut expected_sessions, false);
        compare(
            &format!("{name}[{index}].sessions"),
            &actual_sessions,
            &expected_sessions,
            &mut failures,
        );

        // Track the session file for `$SESSION` in the next step.
        if let Value::Object(map) = &actual_sessions {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            if let Some(first) = keys.first() {
                // keys are root-relative after normalization; recover the real path
                let mut real: Vec<PathBuf> = Vec::new();
                collect_paths(&root.join("agent"), &mut real);
                collect_paths(&root.join("custom"), &mut real);
                real.sort();
                session = real.first().cloned();
                let _ = first;
            }
        }
    }

    // workFiles.
    let mut work_files = serde_json::Map::new();
    if let Ok(read) = std::fs::read_dir(&work) {
        let mut names: Vec<String> = read
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        for file in names {
            if input["binaryFiles"]
                .as_object()
                .is_some_and(|b| b.contains_key(&file))
            {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(work.join(&file)) {
                work_files.insert(file, Value::String(text));
            }
        }
    }
    let actual_work = Value::Object(work_files);
    compare(
        &format!("{name}.workFiles"),
        &actual_work,
        &case["expected"]["workFiles"],
        &mut failures,
    );

    drop(temp);
    if failures.is_empty() {
        Ok(())
    } else {
        failures.truncate(6);
        Err(format!("{name}: {}", failures.join("\n  ")))
    }
}

pub fn collect_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    if let Ok(read) = std::fs::read_dir(dir) {
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_paths(&path, out);
            } else if path.extension().is_some_and(|e| e == "jsonl") {
                out.push(path);
            }
        }
    }
}

/// The live members of process group `group` as `ps` lines (`pid pgid
/// stat command`). Zombies are dead: in a container whose init does not
/// reap, a killed tool's processes stay as zombies, which `kill -0` still
/// reports as present.
pub(super) fn live_group_members(group: i64) -> Vec<String> {
    // A missing `ps` must fail the test, not read as "no survivors".
    let ps = Command::new("ps")
        .args(["-eo", "pid,pgid,stat,args"])
        .output()
        .expect("ps lists processes");
    let listing = String::from_utf8_lossy(&ps.stdout);
    let header = listing.lines().next().unwrap_or_default();
    assert!(
        header.contains("PGID") && header.contains("STAT"),
        "ps without pgid/stat columns: {header}"
    );
    listing
        .lines()
        .filter(|line| {
            let mut fields = line.split_whitespace();
            let pgid = fields.nth(1).and_then(|p| p.parse::<i64>().ok());
            let stat = fields.next().unwrap_or("Z");
            pgid == Some(group) && !stat.starts_with('Z')
        })
        .map(str::to_owned)
        .collect()
}

pub(super) async fn block_writer(
    reader: std::sync::Arc<ovo_harness::AgentSession>,
) -> (std::sync::mpsc::Sender<()>, tokio::task::JoinHandle<()>) {
    let (entered, blocked) = tokio::sync::oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let read = tokio::spawn(async move {
        reader
            .read_session(move |_| {
                entered.send(()).expect("ready");
                wait.recv_timeout(std::time::Duration::from_secs(30))
                    .expect("release");
            })
            .await
            .expect("read");
    });
    blocked.await.expect("blocked");
    (release, read)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{align_duration_presence, mask};

    #[test]
    fn duration_presence_aligns_only_when_expected_is_numeric() {
        let expected =
            json!({"m": {"role": "assistant", "stopReason": "aborted", "durationMs": 12}});
        let mut absent = json!({"m": {"role": "assistant", "stopReason": "aborted"}});
        align_duration_presence(&mut absent, &expected);
        mask(&mut absent, false);
        let mut expected_masked = expected.clone();
        mask(&mut expected_masked, false);
        assert_eq!(absent, expected_masked, "absent actual aligns to the mask");

        let mut present =
            json!({"m": {"role": "assistant", "stopReason": "aborted", "durationMs": 4}});
        let expected_absent = json!({"m": {"role": "assistant", "stopReason": "aborted"}});
        align_duration_presence(&mut present, &expected_absent);
        assert!(
            present["m"].get("durationMs").is_some(),
            "a present actual is never removed"
        );

        let mut unrelated = json!({"m": {"role": "user"}});
        let expected_without = json!({"m": {"role": "user"}});
        align_duration_presence(&mut unrelated, &expected_without);
        assert!(
            unrelated["m"].get("durationMs").is_none(),
            "no insertion where expected lacks durationMs"
        );
    }

    #[test]
    fn timing_mask_preserves_tool_arguments() {
        let mut tool_update = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "structuredContent": {"wall_time_seconds": 7.2},
                "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {
                "content": [],
                "structuredContent": {"wall_time_seconds": 1.8}
            }
        });
        let expected_update_args = tool_update["args"].clone();
        mask(&mut tool_update, false);
        assert_eq!(
            tool_update["args"], expected_update_args,
            "tool_execution_update args must never be altered by mask"
        );
        assert_eq!(
            tool_update["partialResult"]["structuredContent"]["wall_time_seconds"],
            json!(0),
            "partialResult structuredContent wall_time_seconds is still zeroed"
        );

        let expected_update = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {"content": []}
        });
        let mut actual_update = json!({
            "type": "tool_execution_update",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {
                "nested": {"role": "assistant", "stopReason": "error", "timestamp": 999}
            },
            "partialResult": {"content": []}
        });
        align_duration_presence(&mut actual_update, &expected_update);
        assert!(
            actual_update["args"]["nested"].get("durationMs").is_none(),
            "align_duration_presence must not inject durationMs into tool_execution_update args"
        );

        let mut payload = json!({
            "type": "toolCall",
            "id": "call-1",
            "name": "custom_tool",
            "arguments": {
                "durationMs": 1234,
                "wall_time_seconds": 9.5,
                "structuredContent": {"wall_time_seconds": 7.2},
                "nested": {"role": "assistant", "durationMs": 55, "stopReason": "error", "timestamp": 999}
            },
            "start": {
                "type": "tool_execution_start",
                "toolCallId": "call-1",
                "toolName": "custom_tool",
                "args": {
                    "durationMs": 321,
                    "wall_time_seconds": 3.4,
                    "nested": {"role": "assistant", "durationMs": 12, "stopReason": "error", "timestamp": 888}
                }
            }
        });
        let expected_call_args = payload["arguments"].clone();
        let expected_start_args = payload["start"]["args"].clone();
        mask(&mut payload, false);
        assert_eq!(payload["arguments"], expected_call_args);
        assert_eq!(payload["start"]["args"], expected_start_args);

        let mut actual_call = json!({
            "type": "toolCall",
            "id": "call-1",
            "name": "custom_tool",
            "arguments": {"nested": {"role": "assistant", "stopReason": "error"}}
        });
        align_duration_presence(&mut actual_call, &payload);
        assert!(
            actual_call["arguments"]["nested"]
                .get("durationMs")
                .is_none()
        );
        let mut actual_start = json!({
            "type": "tool_execution_start",
            "toolCallId": "call-1",
            "toolName": "custom_tool",
            "args": {"nested": {"role": "assistant", "stopReason": "error"}}
        });
        align_duration_presence(&mut actual_start, &payload["start"]);
        assert!(actual_start["args"]["nested"].get("durationMs").is_none());
    }
}
