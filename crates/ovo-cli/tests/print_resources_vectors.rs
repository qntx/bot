//! `/// parity: HARNESS-RESOURCES` — replay the upstream print-mode
//! resource vectors against the compiled `ovo` binary.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::excessive_nesting,
    clippy::too_many_lines,
    clippy::unwrap_in_result,
    clippy::collapsible_if,
    reason = "the vector replay orchestrates subprocesses against frozen shapes; \
              panics are how a vector test fails"
)]

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use common::{
    align_duration_presence, collect_jsonl, compare, encoded_cwd, mask, normalize_root, padded_root,
};
use serde_json::Value;

/// `.pi` path segments in the upstream vectors map to `.ovo` for ovo.
fn pi_to_ovo(text: &str) -> String {
    text.replace(".pi", ".ovo")
}

fn write_mapped(root: &Path, files: &serde_json::Map<String, Value>, substitute: bool) {
    for (file, content) in files {
        let mapped = pi_to_ovo(file);
        let path = root.join(&mapped);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("file parent");
        }
        let text = content.as_str().expect("file text");
        let text = if substitute {
            text.replace("$ROOT", &root.to_string_lossy())
        } else {
            text.to_owned()
        };
        std::fs::write(&path, text).expect("write file");
    }
}

/// `untrusted-context-files`: ovo loads only the agent directory's context
/// file when the project is untrusted (stricter than upstream). Reduce
/// pi's `project_context` section to the agent-dir blocks.
fn reduce_project_context(section: &str) -> String {
    let marker = "<project_instructions path=\"";
    let header_end = section.find(marker).unwrap_or(section.len());
    let header = &section[..header_end];
    let footer = "</project_context>";
    let mut kept: Vec<String> = Vec::new();
    let mut rest = &section[header_end..];
    while let Some(start) = rest.find(marker) {
        let block_start = start;
        let Some(end) = rest[block_start..].find("</project_instructions>") else {
            break;
        };
        let block_end = block_start + end + "</project_instructions>".len();
        let block = &rest[block_start..block_end];
        if block.contains("$ROOT/agent/") {
            kept.push(block.to_owned());
        }
        rest = &rest[block_end..];
    }
    if kept.is_empty() {
        return section.to_owned();
    }
    format!("{header}{}\n{footer}", kept.join("\n\n"))
}

/// `.pi` in upstream's expected output is ovo's `.ovo`: every string the
/// binary embeds (skill locations, diagnostics) spells the ovo name. The
/// token counts those bytes produce differ by the rename's length — see
/// the replay's usage note.
fn pi_to_ovo_values(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (_, child) in map.iter_mut() {
                pi_to_ovo_values(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                pi_to_ovo_values(item);
            }
        }
        Value::String(text) if text.contains(".pi") => {
            *text = pi_to_ovo(text);
        }
        _ => {}
    }
}

/// Zero every numeric usage field: usage counts prompt bytes, so pi's
/// counts are only reproducible where the prompts are byte-identical —
/// they are not wherever `.pi` paths enter the system prompt or the
/// untrusted reduction applies.
fn zero_usage(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(usage) = map.get_mut("usage")
                && let Value::Object(usage) = usage
            {
                for (_, field) in usage.iter_mut() {
                    if field.is_number() {
                        *field = Value::from(0);
                    } else if let Value::Object(cost) = field {
                        for (_, amount) in cost.iter_mut() {
                            if amount.is_number() {
                                *amount = Value::from(0);
                            }
                        }
                    }
                }
            }
            for (_, child) in map.iter_mut() {
                zero_usage(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                zero_usage(item);
            }
        }
        _ => {}
    }
}

/// Zero usage in every session file whose system prompt embeds a `.ovo/`
/// path (pi counted the same bytes as `.pi`, one character shorter per
/// occurrence), and in every file when the untrusted reduction rewrites
/// the prompt.
fn mask_usage_where_renamed(sessions: &mut Value, untrusted: bool) {
    let Value::Object(map) = sessions else {
        return;
    };
    for (_, lines) in map.iter_mut() {
        let embeds_renamed = lines.as_array().is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry
                    .get("message")
                    .and_then(|message| message.get("sections"))
                    .is_some_and(|sections| sections.to_string().contains(".ovo/"))
            })
        });
        if untrusted || embeds_renamed {
            zero_usage(lines);
        }
    }
}

/// Apply the untrusted reduction to the step-0 content of a sessions
/// snapshot: everything at step 0, only the step-0 files afterwards.
fn reduce_step0_sessions(sessions: &mut Value, all: bool, step0_files: &[String]) {
    if all {
        untrusted_reduce(sessions);
        return;
    }
    let Value::Object(map) = sessions else {
        return;
    };
    for (name, lines) in map.iter_mut() {
        if step0_files.iter().any(|file| file == name) {
            untrusted_reduce(lines);
        }
    }
}

fn untrusted_reduce(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (_, child) in map.iter_mut() {
                untrusted_reduce(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                untrusted_reduce(item);
            }
        }
        Value::String(text) if text.starts_with("<project_context>") => {
            *text = reduce_project_context(text);
        }
        _ => {}
    }
}

fn run_resource_case(case: &Value) -> Result<(), String> {
    let name = case["name"].as_str().expect("name");
    let input = &case["input"];
    let untrusted_deviation = name == "resources-untrusted-project-context-files";
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).map_err(|e| e.to_string())?;
    let temp = tempfile::Builder::new()
        .prefix("ovo-print-")
        .tempdir_in(temp_root)
        .map_err(|e| e.to_string())?;
    let root = padded_root(temp.path());
    let work = root.join("work");
    for dir in ["work", "agent", "home", "tmp", "custom"] {
        std::fs::create_dir_all(root.join(dir)).map_err(|e| e.to_string())?;
    }
    // Project files land in work/; the tree materialises relative to the
    // scenario root (home/ entries land inside $HOME); symlinks point at
    // their target's absolute path like upstream's symlinkSync.
    if let Some(files) = input["files"].as_object() {
        let mapped: serde_json::Map<String, Value> = files
            .iter()
            .map(|(key, value)| (format!("work/{}", pi_to_ovo(key)), value.clone()))
            .collect();
        write_mapped(&root, &mapped, true);
    }
    if let Some(tree) = input["tree"].as_object() {
        write_mapped(&root, tree, true);
    }
    if let Some(links) = input["links"].as_object() {
        for (link, target) in links {
            let link_path = root.join(pi_to_ovo(link));
            if let Some(parent) = link_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let target_path = root.join(pi_to_ovo(target.as_str().expect("link target")));
            std::os::unix::fs::symlink(&target_path, &link_path).map_err(|e| e.to_string())?;
        }
    }
    if let Some(files) = input["agentFiles"].as_object() {
        let mapped: serde_json::Map<String, Value> = files
            .iter()
            .map(|(key, value)| (format!("agent/{}", pi_to_ovo(key)), value.clone()))
            .collect();
        write_mapped(&root, &mapped, true);
    }
    let t0 = input["t0"].as_i64().expect("t0");
    let package_dir = input["packageDir"].as_str().expect("packageDir");
    let models = &input["models"];
    let encoded = encoded_cwd(&root);
    let faux_key = match input.get("fauxApiKey") {
        Some(Value::String(key)) => key.clone(),
        _ => String::new(),
    };

    // The untrusted deviation rewrites only what the untrusted step-0 run
    // produced: step 0 wholesale, and the step-0 session files inside later
    // snapshots (a later `--approve` run is trusted and byte-identical).
    let step0_files: Vec<String> = if untrusted_deviation {
        case["expected"]["steps"][0]["sessions"]
            .as_object()
            .map_or_else(Vec::new, |map| map.keys().cloned().collect())
    } else {
        Vec::new()
    };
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
            .env("OVO_TEST_FAUX_LOG_API_KEY", "1")
            .env("OVO_TEST_FAUX_API_KEY", &faux_key)
            .env(
                "OVO_TEST_CLOCK_MS",
                (t0 + 1000 * i64::try_from(index).unwrap_or(0)).to_string(),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(env) = input["env"].as_object() {
            for (key, value) in env {
                command.env(
                    key,
                    value
                        .as_str()
                        .expect("env value")
                        .replace("$ROOT", &root.to_string_lossy()),
                );
            }
        }
        let mut child = command.spawn().expect("spawn ovo");
        let mut stdin = child.stdin.take().expect("stdin");
        let stdin_text = step["stdin"].as_str().unwrap_or("").to_owned();
        let writer = std::thread::spawn(move || {
            drop(stdin.write_all(stdin_text.as_bytes()));
        });
        let output = child.wait_with_output().expect("wait");
        drop(writer.join());
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let exit_code = output.status.code();

        let actual = serde_json::json!({
            "stdout": pi_to_ovo(&stdout.replace(root.to_string_lossy().as_ref(), "$ROOT")),
            "stderr": pi_to_ovo(&stderr.replace(root.to_string_lossy().as_ref(), "$ROOT")),
            "exitCode": exit_code,
        });
        let expected = serde_json::json!({
            "stdout": pi_to_ovo(step["stdout"].as_str().unwrap_or("")),
            "stderr": pi_to_ovo(step["stderr"].as_str().unwrap_or("")),
            "exitCode": step["exitCode"],
        });
        compare(
            &format!("{name}[{index}].outcome"),
            &actual,
            &expected,
            &mut failures,
        );

        // Requests log.
        let requests: Vec<Value> = std::fs::read_to_string(&log)
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("request json"))
            .collect();
        let mut actual_requests = Value::Array(requests);
        let mut expected_requests = step["requests"].clone();
        pi_to_ovo_values(&mut expected_requests);
        if untrusted_deviation && index == 0 {
            untrusted_reduce(&mut expected_requests);
        }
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

        // Sessions. Usage counts prompt bytes; pi's counts are only
        // reproducible where prompts are byte-identical, which they never
        // are when a renamed `.ovo` path embeds in the system prompt (skill
        // or template locations) or the untrusted reduction applies — those
        // files compare with the usage numbers zeroed on both sides.
        let mut sessions = serde_json::Map::new();
        collect_jsonl(&root.join("agent"), &root, &mut sessions);
        collect_jsonl(&root.join("custom"), &root, &mut sessions);
        collect_jsonl(&work, &root, &mut sessions);
        let mut actual_sessions = Value::Object(sessions);
        let mut expected_sessions = step["sessions"].clone();
        pi_to_ovo_values(&mut expected_sessions);
        if untrusted_deviation {
            reduce_step0_sessions(&mut expected_sessions, index == 0, &step0_files);
        }
        mask_usage_where_renamed(&mut actual_sessions, untrusted_deviation);
        mask_usage_where_renamed(&mut expected_sessions, untrusted_deviation);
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
            if !map.is_empty() {
                let mut real: Vec<PathBuf> = Vec::new();
                common::collect_paths(&root.join("agent"), &mut real);
                common::collect_paths(&root.join("custom"), &mut real);
                common::collect_paths(&work, &mut real);
                real.sort();
                session = real.first().cloned();
            }
        }
    }

    drop(temp);
    if failures.is_empty() {
        Ok(())
    } else {
        failures.truncate(6);
        Err(format!("{name}: {}", failures.join("\n  ")))
    }
}

#[test]
fn print_resources_vectors() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/print-resources.json");
    let mut failures = Vec::new();
    for case in &cases {
        if let Err(failure) = run_resource_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}
