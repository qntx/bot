//! PowerShell vector replay and Windows differential parity against pinned pi.

use std::sync::Arc;

use ovo_testkit::support::vector_cases;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::support::{
    CaseRoot, assert_json_eq, execute_tool, expand_root, make_context, normalize,
};

/// parity: TOOLS-POWERSHELL
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn powershell_vectors() {
    let cases = vector_cases("vectors/tools/powershell.json");
    if cfg!(windows) {
        // Non-Windows rejection vectors only apply off Windows; Windows
        // execution parity is proven by `powershell_windows_matches_pi`.
        return;
    }
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let input = case.get("input").expect("input");
        let root = CaseRoot::new();
        let executor = Arc::new(ovo_tools::LocalExecutor::new());
        let context = make_context(&root, input, executor);
        let tool = Arc::new(ovo_tools::PowerShellTool::new(&context));
        let params = expand_root(input.get("params").expect("params"), &root.root_string());
        let outcome = execute_tool(tool, params, CancellationToken::new(), false).await;
        let mut actual = Map::new();
        if let Some(result) = outcome.result {
            actual.insert(String::from("result"), result);
        }
        if let Some(error) = outcome.error {
            actual.insert(String::from("error"), Value::String(error));
        }
        let actual = normalize(&Value::Object(actual), &root.root_string());
        assert_json_eq(name, "result", &actual, &case["expected"]);
    }
}

/// parity: TOOLS-POWERSHELL
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn powershell_windows_matches_pi() {
    #[cfg(windows)]
    windows_live::run().await;
}

mod win_helpers {
    use std::ffi::OsString;
    use std::path::Path;

    use serde_json::{Value, json};

    pub(super) fn strip_windows_verbatim_str(raw: &str) -> String {
        let Some(rest) = raw.strip_prefix(r"\\?\") else {
            return raw.to_owned();
        };
        if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case(r"UNC\") {
            return format!(r"\\{}", &rest[4..]);
        }
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return rest.to_owned();
        }
        raw.to_owned()
    }

    pub(super) fn ps_quote(path: &Path) -> String {
        path.to_string_lossy().replace('\'', "''")
    }

    pub(super) fn pid_probe_command(
        shell_pid: &Path,
        child_pid: &Path,
        emit_ready: bool,
    ) -> String {
        let ready = if emit_ready {
            " [Console]::WriteLine('READY'); [Console]::Out.Flush();"
        } else {
            ""
        };
        format!(
            "$c = Start-Process cmd.exe -ArgumentList '/c','ping -n 60 127.0.0.1 >nul' -PassThru -WindowStyle Hidden; \
             [System.IO.File]::WriteAllText('{}', [string]$PID); \
             [System.IO.File]::WriteAllText('{}', [string]$c.Id);{} \
             Start-Sleep -Seconds 60",
            ps_quote(shell_pid),
            ps_quote(child_pid),
            ready,
        )
    }

    fn is_discovery_env_key(key: &std::ffi::OsStr) -> bool {
        key.eq_ignore_ascii_case("path")
            || key.eq_ignore_ascii_case("programfiles")
            || key.eq_ignore_ascii_case("programfiles(x86)")
            || key.eq_ignore_ascii_case("programw6432")
            || key.eq_ignore_ascii_case("systemroot")
    }

    pub(super) fn build_isolated_env(
        host_env: impl IntoIterator<Item = (OsString, OsString)>,
        path: &str,
        program_files: Option<&Path>,
        system_root: Option<&Path>,
    ) -> Vec<(OsString, OsString)> {
        let mut entries: Vec<(OsString, OsString)> = host_env
            .into_iter()
            .filter(|(key, _)| {
                !key.as_encoded_bytes().starts_with(b"=")
                    && !is_discovery_env_key(key)
                    && !key
                        .to_string_lossy()
                        .to_ascii_uppercase()
                        .starts_with("PI_")
            })
            .collect();
        entries.push((OsString::from("PATH"), OsString::from(path)));
        if let Some(pf) = program_files {
            entries.push((OsString::from("ProgramFiles"), pf.as_os_str().to_owned()));
        }
        if let Some(sr) = system_root {
            entries.push((OsString::from("SystemRoot"), sr.as_os_str().to_owned()));
        }
        entries
    }

    fn last_env_string(env: &[(OsString, OsString)], name: &str) -> Option<String> {
        env.iter()
            .rev()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.to_string_lossy().into_owned())
    }

    /// Boot Node with the real host `SystemRoot` so Winsock initializes cleanly,
    /// and route all simulated PowerShell discovery overrides (and removals)
    /// through `args.env`.
    pub(super) fn prepare_driver_launch(
        env: &[(OsString, OsString)],
        host_system_root: &Path,
        args: &Value,
    ) -> (Vec<(OsString, OsString)>, Value) {
        let simulated_path = last_env_string(env, "PATH");
        let simulated_program_files = last_env_string(env, "ProgramFiles");
        let simulated_system_root = last_env_string(env, "SystemRoot");
        let mut node_env: Vec<(OsString, OsString)> = env
            .iter()
            .filter(|(key, _)| {
                !key.as_encoded_bytes().starts_with(b"=")
                    && !key.eq_ignore_ascii_case("SystemRoot")
                    && !key.eq_ignore_ascii_case("ProgramW6432")
                    && !key.eq_ignore_ascii_case("ProgramFiles(x86)")
            })
            .cloned()
            .collect();
        node_env.push((
            OsString::from("SystemRoot"),
            host_system_root.as_os_str().to_owned(),
        ));
        let mut driver_args = args.clone();
        let object = driver_args
            .as_object_mut()
            .expect("driver args must be a JSON object");
        object.insert(
            String::from("env"),
            json!({
                "PATH": simulated_path,
                "ProgramFiles": simulated_program_files,
                "SystemRoot": simulated_system_root,
                "ProgramW6432": Value::Null,
                "ProgramFiles(x86)": Value::Null,
            }),
        );
        (node_env, driver_args)
    }
}

#[test]
fn driver_launch_boots_node_with_host_system_root() {
    use std::ffi::OsString;
    use std::path::Path;

    use serde_json::{Value, json};

    let host_env = vec![
        (OsString::from("=C:"), OsString::from(r"C:\secret")),
        (OsString::from("=D:"), OsString::from(r"D:\a\bot\bot")),
        (OsString::from("Path"), OsString::from(r"C:\host-path")),
        (
            OsString::from("ProgramFiles"),
            OsString::from(r"C:\Program Files"),
        ),
        (
            OsString::from("ProgramW6432"),
            OsString::from(r"C:\Program Files"),
        ),
        (
            OsString::from("ProgramFiles(x86)"),
            OsString::from(r"C:\Program Files (x86)"),
        ),
        (OsString::from("SystemRoot"), OsString::from(r"C:\Windows")),
        (OsString::from("PI_TEST"), OsString::from("1")),
        (OsString::from("pi_lower"), OsString::from("2")),
        (OsString::from("TEMP"), OsString::from(r"C:\Temp")),
    ];
    let isolated = win_helpers::build_isolated_env(
        host_env,
        r"C:\empty-path",
        Some(Path::new(r"C:\empty-pf")),
        Some(Path::new(r"C:\empty-sr")),
    );
    assert_eq!(
        isolated,
        vec![
            (OsString::from("TEMP"), OsString::from(r"C:\Temp")),
            (OsString::from("PATH"), OsString::from(r"C:\empty-path")),
            (
                OsString::from("ProgramFiles"),
                OsString::from(r"C:\empty-pf")
            ),
            (OsString::from("SystemRoot"), OsString::from(r"C:\empty-sr")),
        ]
    );

    let host_sr = Path::new(r"C:\Windows");
    let env_with_sr = vec![
        (OsString::from("=C:"), OsString::from(r"C:\secret")),
        (OsString::from("PATH"), OsString::from(r"C:\empty-path")),
        (
            OsString::from("ProgramFiles"),
            OsString::from(r"C:\empty-pf"),
        ),
        (
            OsString::from("ProgramW6432"),
            OsString::from(r"C:\Program Files"),
        ),
        (
            OsString::from("ProgramFiles(x86)"),
            OsString::from(r"C:\Program Files (x86)"),
        ),
        (OsString::from("SystemRoot"), OsString::from(r"C:\empty-sr")),
    ];
    let (node_env, driver_args) = win_helpers::prepare_driver_launch(
        &env_with_sr,
        host_sr,
        &json!({ "cwd": r"C:\work", "command": "Write-Output hi" }),
    );
    let sr_entries: Vec<_> = node_env
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("SystemRoot"))
        .collect();
    assert_eq!(sr_entries.len(), 1);
    assert_eq!(sr_entries[0].1, OsString::from(r"C:\Windows"));
    assert!(
        !node_env
            .iter()
            .any(|(k, _)| k.as_encoded_bytes().starts_with(b"="))
    );
    assert!(
        !node_env
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("ProgramW6432"))
    );
    assert!(
        !node_env
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("ProgramFiles(x86)"))
    );
    assert!(
        node_env
            .iter()
            .any(|(k, v)| k == "PATH" && v == r"C:\empty-path")
    );
    assert!(
        node_env
            .iter()
            .any(|(k, v)| k == "ProgramFiles" && v == r"C:\empty-pf")
    );
    assert_eq!(driver_args["cwd"], json!(r"C:\work"));
    assert_eq!(
        driver_args["env"],
        json!({
            "PATH": r"C:\empty-path",
            "ProgramFiles": r"C:\empty-pf",
            "SystemRoot": r"C:\empty-sr",
            "ProgramW6432": Value::Null,
            "ProgramFiles(x86)": Value::Null,
        })
    );

    let env_lower = vec![
        (OsString::from("path"), OsString::from(r"C:\lower-path")),
        (
            OsString::from("programfiles"),
            OsString::from(r"C:\lower-pf"),
        ),
        (OsString::from("systemroot"), OsString::from(r"C:\Fake")),
    ];
    let (node_env_lower, driver_args_lower) =
        win_helpers::prepare_driver_launch(&env_lower, host_sr, &json!({}));
    let sr_lower: Vec<_> = node_env_lower
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("SystemRoot"))
        .collect();
    assert_eq!(sr_lower.len(), 1);
    assert_eq!(sr_lower[0].1, OsString::from(r"C:\Windows"));
    assert_eq!(
        driver_args_lower["env"],
        json!({
            "PATH": r"C:\lower-path",
            "ProgramFiles": r"C:\lower-pf",
            "SystemRoot": r"C:\Fake",
            "ProgramW6432": Value::Null,
            "ProgramFiles(x86)": Value::Null,
        })
    );

    let env_missing = vec![(OsString::from("PATH"), OsString::from(r"C:\empty-path"))];
    let (node_env_missing, driver_args_missing) =
        win_helpers::prepare_driver_launch(&env_missing, host_sr, &json!({}));
    let sr_missing: Vec<_> = node_env_missing
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("SystemRoot"))
        .collect();
    assert_eq!(sr_missing.len(), 1);
    assert_eq!(sr_missing[0].1, OsString::from(r"C:\Windows"));
    assert_eq!(
        driver_args_missing["env"],
        json!({
            "PATH": r"C:\empty-path",
            "ProgramFiles": Value::Null,
            "SystemRoot": Value::Null,
            "ProgramW6432": Value::Null,
            "ProgramFiles(x86)": Value::Null,
        })
    );
}

#[test]
fn windows_paths_strip_verbatim_and_pid_probe_uses_literal_write() {
    use std::path::Path;

    assert_eq!(
        win_helpers::strip_windows_verbatim_str(
            r"\\?\C:\Users\runneradmin\AppData\Local\Temp\.tmp\work"
        ),
        r"C:\Users\runneradmin\AppData\Local\Temp\.tmp\work"
    );
    assert_eq!(
        win_helpers::strip_windows_verbatim_str(r"\\?\D:\a\bot\bot"),
        r"D:\a\bot\bot"
    );
    assert_eq!(
        win_helpers::strip_windows_verbatim_str(r"\\?\UNC\server\share\dir"),
        r"\\server\share\dir"
    );
    assert_eq!(
        win_helpers::strip_windows_verbatim_str(r"\\?\unc\server\share\dir"),
        r"\\server\share\dir"
    );
    for untouched in [
        r"C:\Users\foo",
        r"\\server\share\dir",
        r"\\?\Volume{abc}\foo",
        "/tmp/work",
    ] {
        assert_eq!(
            win_helpers::strip_windows_verbatim_str(untouched),
            untouched
        );
    }

    let shell_pid = Path::new(r"C:\Users\o'neil\cancel-shell.pid");
    let child_pid = Path::new(r"C:\Users\o'neil\cancel-child.pid");
    let ready_cmd = win_helpers::pid_probe_command(shell_pid, child_pid, true);
    assert!(ready_cmd.contains("[System.IO.File]::WriteAllText("));
    assert!(ready_cmd.contains(r"C:\Users\o''neil\cancel-shell.pid"));
    assert!(ready_cmd.contains(r"C:\Users\o''neil\cancel-child.pid"));
    assert!(!ready_cmd.contains("Set-Content -Path"));
    assert!(ready_cmd.contains("READY"));

    let timeout_cmd = win_helpers::pid_probe_command(shell_pid, child_pid, false);
    assert!(timeout_cmd.contains("[System.IO.File]::WriteAllText("));
    assert!(timeout_cmd.contains(r"C:\Users\o''neil\cancel-shell.pid"));
    assert!(timeout_cmd.contains(r"C:\Users\o''neil\cancel-child.pid"));
    assert!(!timeout_cmd.contains("Set-Content -Path"));
    assert!(!timeout_cmd.contains("READY"));
}

#[cfg(windows)]
mod windows_live {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use futures::StreamExt as _;
    use ovo_tools::{
        EnvBase, ExecCommand, ExecEvent, ExecPolicy, ExecRequest, Executor as _, LocalExecutor,
        PowerShellTool, Shell, ToolContext,
    };
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;

    use super::win_helpers;
    use crate::support::{ToolOutcome, execute_tool};

    const EXPECTED_ARGS: [&str; 5] = [
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
    ];
    const UTF8_PRELUDE: &str = concat!(
        "try { [Console]::OutputEncoding=[System.Text.Encoding]::UTF8 } catch ",
        "{}\n"
    );
    const EXIT_SUFFIX: &str = "\n;\nif ($?) { exit 0 }\nif (($LASTEXITCODE -eq 0) -and (\"$($Error[0].FullyQualifiedErrorId)\" -like \"NativeCommandError*\")) { exit 0 }\nexit 1";
    const NO_POWERSHELL_ERROR: &str = "No PowerShell executable found. Install PowerShell or add powershell.exe/pwsh.exe to PATH.";

    const PROBE_CMD: &str = "[Console]::WriteLine((Get-Process -Id $PID).Path); [Console]::WriteLine(([Environment]::GetCommandLineArgs() | Select-Object -Skip 1 | ConvertTo-Json -Compress))";
    const UTF8_CMD: &str = "[Console]::WriteLine([Console]::OutputEncoding.WebName); [Console]::WriteLine(\"caf$([char]0x00E9) $([char]0x4E2D)$([char]0x6587) $([char]::ConvertFromUtf32(0x1F600))\")";
    const STDERR_OK_CMD: &str = "cmd.exe /c \"echo out& echo err 1>&2\" 2>&1";
    const STDERR_FAIL_CMD: &str = "cmd.exe /c \"echo fail 1>&2& exit 7\" 2>&1";
    const NONZERO_CMD: &str = "Write-Output \"failing\"; exit 42";
    const BACKTICK_PROBE_CMD: &str = "[Console]::WriteLine(([Environment]::GetCommandLineArgs() | Select-Object -Skip 1 | ConvertTo-Json -Compress)) # `";
    const BACKTICK_STDERR_CMD: &str = "cmd.exe /c \"echo err 1>&2\" 2>&1 # `";
    const BACKTICK_CONT_CMD: &str = "Write-Output \"ok\" `";

    fn canonical_win32_path(path: &Path) -> PathBuf {
        let canonical = path.canonicalize().expect("canonicalize path");
        PathBuf::from(win_helpers::strip_windows_verbatim_str(
            &canonical.to_string_lossy(),
        ))
    }

    fn repo_root() -> PathBuf {
        canonical_win32_path(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
    }

    fn host_system_root() -> PathBuf {
        std::env::var_os("SystemRoot")
            .filter(|value| !value.is_empty())
            .map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from)
    }

    fn host_system32_exe(name: &str) -> PathBuf {
        let candidate = host_system_root().join("System32").join(name);
        if candidate.exists() {
            candidate
        } else {
            PathBuf::from(name)
        }
    }

    fn find_host_exe(name: &str) -> Option<PathBuf> {
        let output = Command::new(host_system32_exe("where.exe"))
            .arg(name)
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.exists())
    }

    #[expect(
        clippy::print_stdout,
        reason = "skip lines are diagnostic output when optional Node dependencies are absent"
    )]
    fn require_node(root: &Path) -> Option<PathBuf> {
        let pkg = root.join("node_modules/@earendil-works/pi-coding-agent/package.json");
        let found = pkg.exists().then(|| find_host_exe("node.exe")).flatten();
        if found.is_some() {
            return found;
        }
        assert!(
            std::env::var_os("OVO_REQUIRE_NODE").is_none(),
            "node.exe or node_modules/@earendil-works/pi-coding-agent is missing"
        );
        println!("skipping Windows PowerShell parity: node.exe or pi-coding-agent is missing");
        None
    }

    fn isolated_env(
        path: &str,
        program_files: Option<&Path>,
        system_root: Option<&Path>,
    ) -> Vec<(OsString, OsString)> {
        win_helpers::build_isolated_env(std::env::vars_os(), path, program_files, system_root)
    }

    fn join_path_dirs(dirs: &[&Path]) -> String {
        std::env::join_paths(dirs)
            .expect("join PATH")
            .to_string_lossy()
            .into_owned()
    }

    fn driver(
        root: &Path,
        node: &Path,
        env: &[(OsString, OsString)],
        cmd: &str,
        args: &Value,
    ) -> Value {
        let (node_env, driver_args) =
            win_helpers::prepare_driver_launch(env, &host_system_root(), args);
        let output = Command::new(node)
            .arg("scripts/parity/powershell-windows-driver.ts")
            .arg(cmd)
            .arg(driver_args.to_string())
            .current_dir(root)
            .env_clear()
            .envs(node_env.iter().map(|(k, v)| (k, v)))
            .output()
            .unwrap_or_else(|e| panic!("driver {cmd}: {e}"));
        assert!(
            output.status.success(),
            "driver {cmd} failed\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let line = stdout.lines().last().unwrap_or_default();
        ovo_ai::json::from_str(line).unwrap_or_else(|e| panic!("driver {cmd} json {line}: {e}"))
    }

    async fn run_ovo_tool(
        cwd: &Path,
        temp: &Path,
        env: &[(OsString, OsString)],
        params: Value,
        cancel_on_first_output: bool,
    ) -> ToolOutcome {
        let executor = Arc::new(LocalExecutor::new());
        let context = ToolContext::new(cwd.to_owned(), executor)
            .expect("context")
            .with_temp_dir(temp.to_owned())
            .with_bin_dir(None)
            .with_env_base(EnvBase::Explicit(env.to_vec()));
        let tool = Arc::new(PowerShellTool::new(&context));
        execute_tool(
            tool,
            params,
            CancellationToken::new(),
            cancel_on_first_output,
        )
        .await
    }

    async fn run_ovo_ops(
        cwd: &Path,
        env: &[(OsString, OsString)],
        command: &str,
    ) -> (i32, Vec<u8>) {
        let executor = LocalExecutor::new();
        let mut policy = ExecPolicy::new(cwd.to_owned());
        policy.env.base = EnvBase::Explicit(env.to_vec());
        let request = ExecRequest::new(
            ExecCommand::Shell {
                shell: Shell::PowerShell,
                command: command.to_owned(),
            },
            policy,
            CancellationToken::new(),
        );
        let mut run = executor.exec(request);
        let mut output = Vec::new();
        while let Some(event) = run.next().await {
            match event {
                ExecEvent::Output(bytes) | ExecEvent::Stderr(bytes) => {
                    output.extend_from_slice(&bytes);
                }
                ExecEvent::Exit(result) => {
                    let exit = result.expect("exec exit");
                    return (exit.code.expect("exit code"), output);
                }
                _ => {}
            }
        }
        panic!("exec stream ended without exit");
    }

    fn normalize_tool_result(label: &str, value: &Value) -> Value {
        let mut normalized = value.clone();
        let object = normalized
            .as_object_mut()
            .unwrap_or_else(|| panic!("{label}: result must be an object: {value}"));
        if object.get("details") == Some(&Value::Null) {
            object.shift_remove("details");
        }
        if object.get("isError") == Some(&Value::Null) {
            object.shift_remove("isError");
        }
        if let Some(structured) = object
            .get_mut("structuredContent")
            .and_then(Value::as_object_mut)
        {
            let wall = structured
                .get("wall_time_seconds")
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{label}: missing wall_time_seconds: {value}"));
            assert!(
                wall.is_finite() && wall >= 0.0,
                "{label}: invalid wall_time_seconds {wall}"
            );
            structured.insert(String::from("wall_time_seconds"), json!(0.0));
        }
        normalized
    }

    fn result_text<'a>(label: &str, result: &'a Value) -> &'a str {
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}: missing text content: {result}"))
    }

    fn parse_probe_output(label: &str, text: &str) -> (String, Vec<String>) {
        let mut lines = text.lines();
        let exe = lines
            .next()
            .unwrap_or_else(|| panic!("{label}: missing exe line in {text:?}"))
            .trim()
            .to_owned();
        let argv_line = lines
            .next()
            .unwrap_or_else(|| panic!("{label}: missing argv line in {text:?}"))
            .trim();
        let argv: Vec<String> = serde_json::from_str(argv_line)
            .unwrap_or_else(|e| panic!("{label}: argv json {argv_line:?}: {e}"));
        (exe, argv)
    }

    async fn compare_tool_command(
        label: &str,
        root: &Path,
        node: &Path,
        cwd: &Path,
        temp: &Path,
        env: &[(OsString, OsString)],
        command: &str,
    ) -> Value {
        let pi_resp = driver(
            root,
            node,
            env,
            "exec-tool",
            &json!({ "cwd": cwd, "command": command }),
        );
        assert_eq!(pi_resp["ok"], json!(true), "{label}: pi failed: {pi_resp}");
        let pi_result = normalize_tool_result(&format!("{label}/pi"), &pi_resp["result"]);
        let ovo_outcome = run_ovo_tool(cwd, temp, env, json!({ "command": command }), false).await;
        assert!(
            ovo_outcome.error.is_none(),
            "{label}: ovo errored: {:?}",
            ovo_outcome.error
        );
        let ovo_result = normalize_tool_result(
            &format!("{label}/ovo"),
            &ovo_outcome.result.expect("ovo result"),
        );
        assert_eq!(
            ovo_result, pi_result,
            "{label}: tool result mismatch\novo: {ovo_result}\npi:  {pi_result}"
        );
        ovo_result
    }

    async fn compare_raw_ops(
        label: &str,
        root: &Path,
        node: &Path,
        cwd: &Path,
        env: &[(OsString, OsString)],
        command: &str,
    ) {
        let pi_ops = driver(
            root,
            node,
            env,
            "exec-ops",
            &json!({ "cwd": cwd, "command": command }),
        );
        assert_eq!(
            pi_ops["ok"],
            json!(true),
            "{label}: pi ops failed: {pi_ops}"
        );
        let pi_exit = pi_ops["exitCode"].as_i64().expect("pi exitCode") as i32;
        let pi_bytes = STANDARD
            .decode(pi_ops["outputBase64"].as_str().expect("outputBase64"))
            .expect("decode outputBase64");
        let (ovo_exit, ovo_bytes) = run_ovo_ops(cwd, env, command).await;
        assert_eq!(ovo_exit, pi_exit, "{label}: ops exit code mismatch");
        assert_eq!(ovo_bytes, pi_bytes, "{label}: ops raw UTF-8 bytes mismatch");
    }

    fn assert_exe_eq_ci(label: &str, actual: &str, expected: &str) {
        assert!(
            actual.eq_ignore_ascii_case(expected),
            "{label}: exe mismatch: actual={actual:?} expected={expected:?}"
        );
    }

    fn pid_running(pid: u32) -> bool {
        let output = Command::new(host_system32_exe("tasklist.exe"))
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
            .expect("tasklist");
        let stdout = String::from_utf8_lossy(&output.stdout);
        stdout.contains(&format!("\"{pid}\""))
    }

    async fn wait_pid_gone(pid: u32) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while pid_running(pid) {
            assert!(Instant::now() < deadline, "pid {pid} still running");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    fn read_pid_file(path: &Path) -> u32 {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read pid file {}: {e}", path.display()))
            .trim()
            .parse()
            .expect("parse pid")
    }

    pub(super) async fn run() {
        let root = repo_root();
        let Some(node) = require_node(&root) else {
            return;
        };
        let system_root = host_system_root();
        let system32 = system_root.join("System32");
        let ps51_exe = system32.join("WindowsPowerShell\\v1.0\\powershell.exe");
        assert!(
            ps51_exe.exists(),
            "missing Windows PowerShell 5.1: {}",
            ps51_exe.display()
        );
        let ps51_dir = ps51_exe.parent().expect("ps51 parent");

        let real_pf = std::env::var_os("ProgramFiles")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .expect("ProgramFiles env");
        let pf_pwsh = real_pf.join("PowerShell\\7\\pwsh.exe");
        let pwsh_exe = find_host_exe("pwsh.exe")
            .or_else(|| pf_pwsh.exists().then_some(pf_pwsh.clone()))
            .expect("pwsh.exe must be installed on Windows CI");
        let pwsh_dir = pwsh_exe.parent().expect("pwsh parent");

        let temp = tempfile::tempdir().expect("tempdir");
        let base = canonical_win32_path(temp.path());
        assert!(!root.to_string_lossy().starts_with(r"\\?\"));
        assert!(!base.to_string_lossy().starts_with(r"\\?\"));
        let work = base.join("work");
        let spill = base.join("tmp");
        let empty_path = base.join("empty-path");
        let empty_pf = base.join("empty-pf");
        let empty_sr = base.join("empty-sr");
        for dir in [&work, &spill, &empty_path, &empty_pf, &empty_sr] {
            std::fs::create_dir_all(dir).expect("mkdir");
        }

        // 1. Both pwsh.exe and Windows PowerShell 5.1 discoverable: pwsh wins.
        let both_path = join_path_dirs(&[pwsh_dir, ps51_dir, &system32]);
        let both_env = isolated_env(&both_path, Some(&real_pf), Some(&system_root));
        let pi_both_cfg = driver(&root, &node, &both_env, "config", &json!({}));
        assert_eq!(pi_both_cfg["ok"], json!(true), "{pi_both_cfg}");
        let pi_both_shell = pi_both_cfg["shell"].as_str().expect("shell");
        assert_exe_eq_ci(
            &format!("both/config ({pi_both_cfg})"),
            pi_both_shell,
            &pwsh_exe.to_string_lossy(),
        );
        assert_eq!(pi_both_cfg["args"], json!(EXPECTED_ARGS));

        let probe_both = compare_tool_command(
            "both/probe",
            &root,
            &node,
            &work,
            &spill,
            &both_env,
            PROBE_CMD,
        )
        .await;
        let (exe, argv) = parse_probe_output("both/probe", result_text("both/probe", &probe_both));
        assert_exe_eq_ci("both/probe-exe", &exe, pi_both_shell);
        assert_eq!(&argv[..5], &EXPECTED_ARGS);
        assert!(
            argv[5].starts_with(UTF8_PRELUDE),
            "missing prelude: {:?}",
            argv[5]
        );
        assert!(
            !argv[5].contains("$LASTEXITCODE"),
            "pwsh must omit suffix: {:?}",
            argv[5]
        );

        let utf8_both = compare_tool_command(
            "both/utf8",
            &root,
            &node,
            &work,
            &spill,
            &both_env,
            UTF8_CMD,
        )
        .await;
        let utf8_both_text = result_text("both/utf8", &utf8_both);
        assert!(
            utf8_both_text.to_ascii_lowercase().contains("utf-8"),
            "{utf8_both_text}"
        );
        assert!(
            utf8_both_text.contains("caf\u{00e9} \u{4e2d}\u{6587} \u{1f600}"),
            "{utf8_both_text}"
        );
        compare_raw_ops("both/utf8-ops", &root, &node, &work, &both_env, UTF8_CMD).await;

        let stderr_both = compare_tool_command(
            "both/stderr-ok",
            &root,
            &node,
            &work,
            &spill,
            &both_env,
            STDERR_OK_CMD,
        )
        .await;
        assert_eq!(stderr_both["structuredContent"]["exit_code"], json!(0));
        assert!(stderr_both.get("isError").is_none(), "{stderr_both}");

        let nonzero_both = compare_tool_command(
            "both/nonzero",
            &root,
            &node,
            &work,
            &spill,
            &both_env,
            NONZERO_CMD,
        )
        .await;
        assert_eq!(nonzero_both["structuredContent"]["exit_code"], json!(42));
        assert_eq!(nonzero_both["isError"], json!(true));

        let backtick_both = compare_tool_command(
            "both/backtick",
            &root,
            &node,
            &work,
            &spill,
            &both_env,
            BACKTICK_PROBE_CMD,
        )
        .await;
        assert_eq!(backtick_both["structuredContent"]["exit_code"], json!(0));

        // 2. ProgramFiles PowerShell 7 beats Windows PowerShell 5.1 on PATH.
        if pf_pwsh.exists() {
            let pf_path = join_path_dirs(&[ps51_dir, &system32]);
            let pf_env = isolated_env(&pf_path, Some(&real_pf), Some(&system_root));
            let pi_pf_cfg = driver(&root, &node, &pf_env, "config", &json!({}));
            assert_eq!(pi_pf_cfg["ok"], json!(true), "{pi_pf_cfg}");
            let pi_pf_shell = pi_pf_cfg["shell"].as_str().expect("shell");
            assert_exe_eq_ci(
                &format!("pf/config ({pi_pf_cfg})"),
                pi_pf_shell,
                &pf_pwsh.to_string_lossy(),
            );
            let probe_pf =
                compare_tool_command("pf/probe", &root, &node, &work, &spill, &pf_env, PROBE_CMD)
                    .await;
            let (exe, _) = parse_probe_output("pf/probe", result_text("pf/probe", &probe_pf));
            assert_exe_eq_ci("pf/probe-exe", &exe, pi_pf_shell);
        }

        // 3. Only Windows PowerShell 5.1 discoverable (via SystemRoot fallback).
        let ps51_path = join_path_dirs(&[&empty_path, &system32]);
        let ps51_env = isolated_env(&ps51_path, Some(&empty_pf), Some(&system_root));
        let pi_51_cfg = driver(&root, &node, &ps51_env, "config", &json!({}));
        assert_eq!(pi_51_cfg["ok"], json!(true), "{pi_51_cfg}");
        let pi_51_shell = pi_51_cfg["shell"].as_str().expect("shell");
        assert_exe_eq_ci(
            &format!("ps51/config ({pi_51_cfg})"),
            pi_51_shell,
            &ps51_exe.to_string_lossy(),
        );
        assert_eq!(pi_51_cfg["args"], json!(EXPECTED_ARGS));

        let probe_51 = compare_tool_command(
            "ps51/probe",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            PROBE_CMD,
        )
        .await;
        let (exe, argv) = parse_probe_output("ps51/probe", result_text("ps51/probe", &probe_51));
        assert_exe_eq_ci("ps51/probe-exe", &exe, pi_51_shell);
        assert_eq!(&argv[..5], &EXPECTED_ARGS);
        assert!(
            argv[5].starts_with(UTF8_PRELUDE),
            "missing prelude: {:?}",
            argv[5]
        );
        assert!(
            argv[5].ends_with(EXIT_SUFFIX),
            "missing 5.1 exit suffix: {:?}",
            argv[5]
        );

        let utf8_51 = compare_tool_command(
            "ps51/utf8",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            UTF8_CMD,
        )
        .await;
        let utf8_51_text = result_text("ps51/utf8", &utf8_51);
        assert!(
            utf8_51_text.to_ascii_lowercase().contains("utf-8"),
            "{utf8_51_text}"
        );
        assert!(
            utf8_51_text.contains("caf\u{00e9} \u{4e2d}\u{6587} \u{1f600}"),
            "{utf8_51_text}"
        );
        compare_raw_ops("ps51/utf8-ops", &root, &node, &work, &ps51_env, UTF8_CMD).await;

        let stderr_ok_51 = compare_tool_command(
            "ps51/stderr-ok",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            STDERR_OK_CMD,
        )
        .await;
        assert_eq!(stderr_ok_51["structuredContent"]["exit_code"], json!(0));
        assert!(stderr_ok_51.get("isError").is_none(), "{stderr_ok_51}");

        let stderr_fail_51 = compare_tool_command(
            "ps51/stderr-fail",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            STDERR_FAIL_CMD,
        )
        .await;
        assert_ne!(stderr_fail_51["structuredContent"]["exit_code"], json!(0));
        assert_eq!(stderr_fail_51["isError"], json!(true));

        let nonzero_51 = compare_tool_command(
            "ps51/nonzero",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            NONZERO_CMD,
        )
        .await;
        assert_eq!(nonzero_51["structuredContent"]["exit_code"], json!(42));
        assert_eq!(nonzero_51["isError"], json!(true));

        let bt_probe_51 = compare_tool_command(
            "ps51/backtick-argv",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            BACKTICK_PROBE_CMD,
        )
        .await;
        assert_eq!(bt_probe_51["structuredContent"]["exit_code"], json!(0));
        let bt_argv: Vec<String> =
            serde_json::from_str(result_text("ps51/backtick-argv", &bt_probe_51).trim())
                .expect("backtick argv json");
        assert!(
            !bt_argv[5].contains("$LASTEXITCODE"),
            "suffix must be omitted: {:?}",
            bt_argv[5]
        );
        assert!(
            !bt_argv[5].contains("NativeCommandError"),
            "suffix must be omitted: {:?}",
            bt_argv[5]
        );

        let bt_stderr_51 = compare_tool_command(
            "ps51/backtick-stderr",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            BACKTICK_STDERR_CMD,
        )
        .await;
        assert_eq!(bt_stderr_51["structuredContent"]["exit_code"], json!(1));
        assert_eq!(bt_stderr_51["isError"], json!(true));

        compare_tool_command(
            "ps51/backtick-cont",
            &root,
            &node,
            &work,
            &spill,
            &ps51_env,
            BACKTICK_CONT_CMD,
        )
        .await;

        // 4. Missing both pwsh.exe and powershell.exe returns the exact upstream error.
        let none_env = isolated_env(
            &empty_path.to_string_lossy(),
            Some(&empty_pf),
            Some(&empty_sr),
        );
        let pi_none_cfg = driver(&root, &node, &none_env, "config", &json!({}));
        assert_eq!(pi_none_cfg["ok"], json!(false), "{pi_none_cfg}");
        assert_eq!(pi_none_cfg["error"], json!(NO_POWERSHELL_ERROR));

        let pi_none_tool = driver(
            &root,
            &node,
            &none_env,
            "exec-tool",
            &json!({ "cwd": work, "command": "Write-Output hi" }),
        );
        assert_eq!(pi_none_tool["ok"], json!(false), "{pi_none_tool}");
        assert_eq!(pi_none_tool["error"], json!(NO_POWERSHELL_ERROR));

        let ovo_none = run_ovo_tool(
            &work,
            &spill,
            &none_env,
            json!({ "command": "Write-Output hi" }),
            false,
        )
        .await;
        assert_eq!(ovo_none.error.as_deref(), Some(NO_POWERSHELL_ERROR));

        // 5. Child process tree is reaped on cancellation and timeout.
        let cancel_shell = work.join("cancel-shell.pid");
        let cancel_child = work.join("cancel-child.pid");
        let cancel_cmd = win_helpers::pid_probe_command(&cancel_shell, &cancel_child, true);
        let cancel_outcome = run_ovo_tool(
            &work,
            &spill,
            &both_env,
            json!({ "command": cancel_cmd }),
            true,
        )
        .await;
        let cancel_err = cancel_outcome.error.expect("cancel error");
        assert!(cancel_err.contains("Command aborted"), "{cancel_err}");
        wait_pid_gone(read_pid_file(&cancel_shell)).await;
        wait_pid_gone(read_pid_file(&cancel_child)).await;

        let timeout_shell = work.join("timeout-shell.pid");
        let timeout_child = work.join("timeout-child.pid");
        let timeout_cmd = win_helpers::pid_probe_command(&timeout_shell, &timeout_child, false);
        let timeout_outcome = run_ovo_tool(
            &work,
            &spill,
            &both_env,
            json!({ "command": timeout_cmd, "timeout": 3 }),
            false,
        )
        .await;
        let timeout_err = timeout_outcome.error.expect("timeout error");
        assert!(
            timeout_err.contains("Command timed out after 3 seconds"),
            "{timeout_err}"
        );
        wait_pid_gone(read_pid_file(&timeout_shell)).await;
        wait_pid_gone(read_pid_file(&timeout_child)).await;
    }
}
