//! `/// parity: HARNESS-PRINT-CONFIG` — replay the upstream print-mode
//! configuration vectors against the compiled `ovo` binary.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::excessive_nesting,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::collapsible_if,
    clippy::unwrap_in_result,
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

/// `engine-error-text` (parity.json): the V8 `JSON.parse` detail differs
/// from `serde_json`'s. The detail — after `settings.json: ` to the end of
/// the line, after `Failed to parse models.json: ` up to `\n\nFile:` —
/// blanks out on both sides; the surrounding template compares verbatim.
fn mask_engine_detail(text: &str) -> String {
    let mut out = text.to_owned();
    for (marker, terminator) in [
        ("settings.json: ", "\n"),
        ("Failed to parse models.json: ", "\n\nFile:"),
    ] {
        if let Some(start) = out.find(marker) {
            let detail_start = start + marker.len();
            let detail_end = out[detail_start..]
                .find(terminator)
                .map_or(out.len(), |index| detail_start + index);
            out.replace_range(detail_start..detail_end, "<engine-detail>");
        }
    }
    out
}

fn write_work_files(work: &Path, input: &Value) {
    if let Some(files) = input["files"].as_object() {
        for (file, content) in files {
            let mapped = pi_to_ovo(file);
            let path = work.join(&mapped);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("file parent");
            }
            std::fs::write(&path, content.as_str().expect("file text")).expect("write");
        }
    }
    if let Some(files) = input["binaryFiles"].as_object() {
        use base64::Engine as _;
        for (file, content) in files {
            let mapped = pi_to_ovo(file);
            let path = work.join(&mapped);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("file parent");
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(content.as_str().expect("base64"))
                .expect("decode");
            std::fs::write(&path, bytes).expect("write");
        }
    }
    if let Some(executables) = input["executables"].as_array() {
        for file in executables {
            let mapped = pi_to_ovo(file.as_str().expect("executable name"));
            let path = work.join(&mapped);
            {
                use std::os::unix::fs::PermissionsExt;
                let mut permissions = std::fs::metadata(&path).expect("exec meta").permissions();
                permissions.set_mode(0o755);
                std::fs::set_permissions(&path, permissions).expect("chmod");
            }
        }
    }
}

/// Regular files directly in `dir`, as `prefix/name` entries.
fn collect_flat(dir: &Path, prefix: &str, out: &mut serde_json::Map<String, Value>) {
    if let Ok(read) = std::fs::read_dir(dir) {
        let mut names: Vec<String> = read
            .flatten()
            .filter(|e| e.path().is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        for name in names {
            if let Ok(text) = std::fs::read_to_string(dir.join(&name)) {
                out.insert(format!("{prefix}/{name}"), Value::String(text));
            }
        }
    }
}

fn run_config_case(case: &Value) -> Result<(), String> {
    let name = case["name"].as_str().expect("name");
    let input = &case["input"];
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
    write_work_files(&work, input);
    if let Some(files) = input["agentFiles"].as_object() {
        for (file, content) in files {
            let text = content
                .as_str()
                .expect("agent file text")
                .replace("$ROOT", &root.to_string_lossy());
            let path = root.join("agent").join(file);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("agent file parent");
            }
            std::fs::write(&path, text).expect("write agent file");
        }
    }
    let t0 = input["t0"].as_i64().expect("t0");
    let package_dir = input["packageDir"].as_str().expect("packageDir");
    let models = &input["models"];
    let encoded = encoded_cwd(&root);
    let faux_key = match input.get("fauxApiKey") {
        Some(Value::String(key)) => key.clone(),
        _ => String::new(),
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
            "stderr": mask_engine_detail(&pi_to_ovo(&stderr.replace(root.to_string_lossy().as_ref(), "$ROOT"))),
            "exitCode": exit_code,
        });
        let no_migrations = name == "config-legacy-oauth-json";
        let mut expected_stderr = pi_to_ovo(step["stderr"].as_str().unwrap_or(""));
        if name == "config-project-invalid-settings-untrusted" {
            // `untrusted-project-settings`: upstream's startup settings load
            // reads the project settings before trust and warns about the
            // invalid file; ovo resolves trust first and never reads it.
            expected_stderr = expected_stderr
                .lines()
                .filter(|line| !line.contains("Invalid settings file"))
                .collect::<Vec<_>>()
                .join("\n");
            if !expected_stderr.is_empty() {
                expected_stderr.push('\n');
            }
        }
        // `no-migrations`: upstream silently migrates oauth.json into
        // auth.json; ovo only warns about the legacy layout. The run itself
        // is identical — the `--api-key` runtime override decides the auth.
        let expected = if no_migrations {
            serde_json::json!({
                "stdout": step["stdout"],
                "stderr": "Warning: old pi layout in $ROOT/agent: legacy OAuth credentials $ROOT/agent/oauth.json\n",
                "exitCode": step["exitCode"],
            })
        } else {
            serde_json::json!({
                "stdout": step["stdout"],
                "stderr": mask_engine_detail(&expected_stderr),
                "exitCode": step["exitCode"],
            })
        };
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

        // Sessions, also walked under work/ for `--agent-dir` cases.
        let mut sessions = serde_json::Map::new();
        collect_jsonl(&root.join("agent"), &root, &mut sessions);
        collect_jsonl(&root.join("custom"), &root, &mut sessions);
        collect_jsonl(&work, &root, &mut sessions);
        let mut actual_sessions = Value::Object(sessions);
        let mut expected_sessions = step["sessions"].clone();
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

        // configFiles: regular files directly in agent/ and work/.ovo/.
        // `.pi` in upstream keys maps to `.ovo`; `models-store` is pi's
        // catalog cache, which ovo does not have.
        let mut config_files = serde_json::Map::new();
        collect_flat(&root.join("agent"), "agent", &mut config_files);
        collect_flat(&work.join(".ovo"), "work/.ovo", &mut config_files);
        let mut actual_config = Value::Object(config_files);
        normalize_root(&mut actual_config, &root, &encoded);
        let mut expected_config = serde_json::Map::new();
        if let Some(map) = step["configFiles"].as_object() {
            for (key, value) in map {
                if key == "agent/models-store.json" {
                    continue;
                }
                if no_migrations && (key == "agent/auth.json" || key == "agent/oauth.json.migrated")
                {
                    continue;
                }
                expected_config.insert(pi_to_ovo(key), value.clone());
            }
        }
        if no_migrations {
            // The legacy file itself survives untouched; auth.json carries
            // the startup `{}` like every other case.
            if let Some(content) = input["agentFiles"]["oauth.json"].as_str() {
                expected_config.insert(
                    String::from("agent/oauth.json"),
                    Value::String(content.replace("$ROOT", &root.to_string_lossy())),
                );
            }
            expected_config.insert(
                String::from("agent/auth.json"),
                Value::String(String::from("{}")),
            );
        }
        let mut expected_config = Value::Object(expected_config);
        normalize_root(&mut expected_config, &root, &encoded);
        compare(
            &format!("{name}[{index}].configFiles"),
            &actual_config,
            &expected_config,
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

/// pi → ovo interop: seed a fresh root with pi's step-0 configFiles and
/// session file, run step 1 (`--continue`) with ovo, and compare outcome,
/// requests, and session lines with pi's step 1.
#[test]
fn config_continue_pi_to_ovo() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/print-config.json");
    let case = cases
        .iter()
        .find(|case| case["name"] == "config-continue-with-config")
        .expect("config-continue-with-config");
    let input = &case["input"];
    let steps = case["expected"]["steps"].as_array().expect("steps");
    let (step0, step1) = (&steps[0], &steps[1]);
    let mut failures: Vec<String> = Vec::new();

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
    write_work_files(&work, input);
    let encoded = encoded_cwd(&root);
    let substitute = |text: &str| {
        text.replace("$ENCODED_ROOT", &encoded)
            .replace("$ROOT", &root.to_string_lossy())
    };

    // Pi's step-0 configFiles overwrite the agent dir; the step-0 session
    // file lands at its (substituted) path.
    for (file, content) in step0["configFiles"].as_object().expect("configFiles") {
        let path = root.join(file);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("config parent");
        }
        std::fs::write(&path, substitute(content.as_str().expect("config text")))
            .expect("write config");
    }
    for (file, lines) in step0["sessions"].as_object().expect("sessions") {
        let path = root.join(substitute(file));
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("session parent");
        }
        let mut text = String::new();
        for line in lines.as_array().expect("lines") {
            text.push_str(&substitute(
                &ovo_ai::json::to_string(line).expect("line json"),
            ));
            text.push('\n');
        }
        std::fs::write(&path, text).expect("write session");
    }

    // Step 1 with the ovo binary, same environment as the main replay.
    let t0 = input["t0"].as_i64().expect("t0");
    let package_dir = input["packageDir"].as_str().expect("packageDir");
    let script = root.join("script.json");
    let log = root.join("requests.jsonl");
    std::fs::write(
        &script,
        serde_json::json!({"models": input["models"], "responses": step1["responses"]}).to_string(),
    )
    .expect("script");
    let faux_key = match input.get("fauxApiKey") {
        Some(Value::String(key)) => key.clone(),
        _ => String::new(),
    };
    let argv: Vec<String> = step1["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| substitute(arg.as_str().expect("arg")))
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
        .env("OVO_TEST_CLOCK_MS", (t0 + 1000).to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(env) = input["env"].as_object() {
        for (key, value) in env {
            command.env(key, substitute(value.as_str().expect("env value")));
        }
    }
    let output = command.output().expect("run ovo");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    let actual = serde_json::json!({
        "stdout": pi_to_ovo(&stdout.replace(root.to_string_lossy().as_ref(), "$ROOT")),
        "stderr": mask_engine_detail(&pi_to_ovo(&stderr.replace(root.to_string_lossy().as_ref(), "$ROOT"))),
        "exitCode": output.status.code(),
    });
    let expected = serde_json::json!({
        "stdout": step1["stdout"],
        "stderr": mask_engine_detail(&pi_to_ovo(step1["stderr"].as_str().unwrap_or(""))),
        "exitCode": step1["exitCode"],
    });
    compare("pi-to-ovo.outcome", &actual, &expected, &mut failures);

    let requests: Vec<Value> = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("request json"))
        .collect();
    let mut actual_requests = Value::Array(requests);
    let mut expected_requests = step1["requests"].clone();
    normalize_root(&mut actual_requests, &root, &encoded);
    align_duration_presence(&mut actual_requests, &expected_requests);
    mask(&mut actual_requests, false);
    mask(&mut expected_requests, false);
    compare(
        "pi-to-ovo.requests",
        &actual_requests,
        &expected_requests,
        &mut failures,
    );

    let mut sessions = serde_json::Map::new();
    collect_jsonl(&root.join("agent"), &root, &mut sessions);
    collect_jsonl(&work, &root, &mut sessions);
    let mut actual_sessions = Value::Object(sessions);
    let mut expected_sessions = step1["sessions"].clone();
    normalize_root(&mut actual_sessions, &root, &encoded);
    align_duration_presence(&mut actual_sessions, &expected_sessions);
    mask(&mut actual_sessions, false);
    mask(&mut expected_sessions, false);
    compare(
        "pi-to-ovo.sessions",
        &actual_sessions,
        &expected_sessions,
        &mut failures,
    );

    drop(temp);
    assert!(failures.is_empty(), "{}", failures.join("\n  "));
}

#[test]
fn print_config_vectors() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/print-config.json");
    let mut failures = Vec::new();
    for case in &cases {
        if let Err(failure) = run_config_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}
