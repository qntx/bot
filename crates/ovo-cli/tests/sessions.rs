//! `CLI-SESSIONS` — `ovo sessions list` / `ovo sessions delete` through the
//! real binary.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::shadow_unrelated,
    reason = "subprocess integration tests"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct Root {
    _temp: tempfile::TempDir,
    root: PathBuf,
}

impl Root {
    fn new() -> Self {
        let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
        let temp = tempfile::Builder::new()
            .prefix("ovo-sessions-test-")
            .tempdir_in(temp_root)
            .expect("tempdir");
        let root = temp.path().to_path_buf();
        for dir in ["work", "other", "home", "tmp", "agent"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        Self { _temp: temp, root }
    }

    fn command(&self, argv: &[&str], cwd: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
        command
            .args(argv)
            .current_dir(self.root.join(cwd))
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", self.root.join("home"))
            .env("TMPDIR", self.root.join("tmp"))
            .env("TZ", "UTC")
            .env("OVO_CODING_AGENT_DIR", self.root.join("agent"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(&self, argv: &[&str], cwd: &str) -> (String, String, i32) {
        let output = self.command(argv, cwd).output().expect("run ovo sessions");
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.code().unwrap_or(-1),
        )
    }
}

/// `--${cwd without leading slash, separators to -}--`
fn encoded(cwd: &Path) -> String {
    let stripped = cwd.to_string_lossy();
    let stripped = stripped.trim_prefix('/');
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
    format!("--{encoded}--")
}

fn session_dir(root: &Root, cwd: &Path) -> PathBuf {
    root.root.join("agent").join("sessions").join(encoded(cwd))
}

fn write_session(dir: &Path, id: &str, cwd: &str, activity_ms: i64, first_text: &str) -> PathBuf {
    std::fs::create_dir_all(dir).expect("session dir");
    let path = dir.join(format!("2026-01-02T03-04-05-678Z_{id}.jsonl"));
    let header = serde_json::json!({
        "type": "session", "version": 3, "id": id,
        "timestamp": "2026-01-02T03:04:05.678Z", "cwd": cwd,
    });
    let user = serde_json::json!({
        "type": "message", "id": "00000001", "parentId": null,
        "timestamp": "2026-01-02T03:04:05.678Z",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": first_text}],
            "timestamp": activity_ms,
        },
    });
    let mut content = format!(
        "{}\n{}\n",
        ovo_ai::json::to_string(&header).expect("header"),
        ovo_ai::json::to_string(&user).expect("user")
    );
    std::fs::write(&path, &mut content).expect("session file");
    path
}

fn append_name(path: &Path, name: &str) {
    let entry = serde_json::json!({
        "type": "session_info", "id": "00000002", "parentId": "00000001",
        "timestamp": "2026-01-02T03:04:05.678Z", "name": name,
    });
    let mut content = std::fs::read_to_string(path).expect("read");
    content.push_str(&ovo_ai::json::to_string(&entry).expect("entry"));
    content.push('\n');
    std::fs::write(path, content).expect("write");
}

#[test]
/// parity: CLI-SESSIONS
fn list_shows_only_current_cwd_sessions_sorted_by_modified_desc() {
    let root = Root::new();
    let work = root.root.join("work");
    let other = root.root.join("other");
    let work_dir = session_dir(&root, &work);
    write_session(
        &work_dir,
        "aaaa1111",
        &work.to_string_lossy(),
        1_767_323_045_000,
        "older",
    );
    write_session(
        &work_dir,
        "bbbb2222",
        &work.to_string_lossy(),
        1_767_323_046_000,
        "newer",
    );
    let other_dir = session_dir(&root, &other);
    write_session(
        &other_dir,
        "cccc3333",
        &other.to_string_lossy(),
        1_767_323_047_000,
        "other cwd",
    );

    let (stdout, stderr, code) = root.run(&["sessions", "list"], "work");
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {stdout}");
    assert!(lines[0].contains("bbbb2222"), "newest first: {}", lines[0]);
    assert!(lines[1].contains("aaaa1111"), "oldest second: {}", lines[1]);
    assert!(!stdout.contains("cccc3333"), "other cwd excluded");
    // Columns: path, modified ISO, messageCount, title.
    let columns: Vec<&str> = lines[0].split('\t').collect();
    assert_eq!(columns.len(), 4, "columns: {columns:?}");
    assert_eq!(columns[1], "2026-01-02T03:04:06.000Z", "iso modified");
    assert_eq!(columns[2], "1", "message count");
    assert_eq!(columns[3], "newer", "title");
}

#[test]
/// parity: CLI-SESSIONS
fn list_all_adds_cwd_column_and_other_projects() {
    let root = Root::new();
    let work = root.root.join("work");
    let other = root.root.join("other");
    let work_dir = session_dir(&root, &work);
    write_session(
        &work_dir,
        "aaaa1111",
        &work.to_string_lossy(),
        1_767_323_045_000,
        "in work",
    );
    let other_dir = session_dir(&root, &other);
    write_session(
        &other_dir,
        "cccc3333",
        &other.to_string_lossy(),
        1_767_323_046_000,
        "in other",
    );

    let (stdout, stderr, code) = root.run(&["sessions", "list", "--all"], "work");
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout: {stdout}");
    let columns: Vec<&str> = lines[0].split('\t').collect();
    assert_eq!(columns.len(), 5, "columns: {columns:?}");
    assert_eq!(columns[3], other.to_string_lossy(), "cwd column");
    assert!(lines[1].contains(&work.to_string_lossy().to_string()));
}

#[test]
/// parity: CLI-SESSIONS
fn list_uses_session_name_as_title() {
    let root = Root::new();
    let work = root.root.join("work");
    let work_dir = session_dir(&root, &work);
    let path = write_session(
        &work_dir,
        "aaaa1111",
        &work.to_string_lossy(),
        1_767_323_045_000,
        "first text",
    );
    append_name(&path, "Renamed session");
    let (stdout, stderr, code) = root.run(&["sessions", "list"], "work");
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("Renamed session"), "stdout: {stdout}");
    assert!(!stdout.contains("first text"));
}

#[test]
/// parity: CLI-SESSIONS
fn list_replaces_control_characters_and_trims() {
    let root = Root::new();
    let work = root.root.join("work");
    let work_dir = session_dir(&root, &work);
    write_session(
        &work_dir,
        "aaaa1111",
        &work.to_string_lossy(),
        1_767_323_045_000,
        "\n\ttabbed\x7f text\n",
    );
    let (stdout, stderr, code) = root.run(&["sessions", "list"], "work");
    assert_eq!(code, 0, "stderr: {stderr}");
    let title = stdout
        .lines()
        .next()
        .and_then(|line| line.split('\t').nth(3));
    assert_eq!(title, Some("tabbed  text"), "stdout: {stdout}");
}

#[test]
/// parity: CLI-SESSIONS
fn list_with_session_dir_flag() {
    let root = Root::new();
    let work = root.root.join("work");
    let custom = root.root.join("custom-sessions");
    let id_dir = custom.join(encoded(&work));
    std::fs::create_dir_all(&id_dir).expect("custom dir");
    // Custom session dir layout: the flat directory holds the files.
    let path = custom.join("2026-01-02T03-04-05-678Z_aaaa1111.jsonl");
    let header = serde_json::json!({
        "type": "session", "version": 3, "id": "aaaa1111",
        "timestamp": "2026-01-02T03:04:05.678Z", "cwd": work.to_string_lossy(),
    });
    std::fs::write(
        &path,
        format!("{}\n", ovo_ai::json::to_string(&header).expect("h")),
    )
    .expect("f");
    let (stdout, stderr, code) = root.run(
        &[
            "sessions",
            "list",
            "--session-dir",
            custom.to_str().expect("str"),
        ],
        "work",
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("aaaa1111"), "stdout: {stdout}");
    // And without the flag the session is not visible.
    let (stdout, _, code) = root.run(&["sessions", "list"], "work");
    assert_eq!(code, 0);
    assert!(stdout.is_empty(), "stdout: {stdout}");
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
enum SessionDirInput {
    FlagRelative,
    FlagAbsolute,
    Environment,
    Setting,
}

#[cfg(unix)]
#[test]
/// parity: CLI-SESSIONS
fn sessions_list_and_delete_use_the_resolved_session_dir() {
    for input in [
        SessionDirInput::FlagRelative,
        SessionDirInput::FlagAbsolute,
        SessionDirInput::Environment,
        SessionDirInput::Setting,
    ] {
        let root = Root::new();
        let work = root.root.join("work");
        let external_child = root.root.join("external").join("child");
        std::fs::create_dir_all(&external_child).expect("external child");
        std::os::unix::fs::symlink(&external_child, work.join("link")).expect("symlink");
        let saved = work.join("saved");
        let path = write_session(
            &saved,
            "dddd5555aaaa",
            &work.to_string_lossy(),
            1_767_323_045_000,
            "resolved directory",
        );
        let relative = "link/../saved";
        let absolute = work.join(relative);
        let absolute = absolute.to_string_lossy();
        let session_dir_arg = match input {
            SessionDirInput::FlagRelative => Some(relative),
            SessionDirInput::FlagAbsolute => Some(absolute.as_ref()),
            SessionDirInput::Environment | SessionDirInput::Setting => None,
        };
        let env_dir = match input {
            SessionDirInput::Environment => Some(relative),
            _ => None,
        };
        if matches!(input, SessionDirInput::Setting) {
            std::fs::write(
                root.root.join("agent").join("settings.json"),
                serde_json::json!({ "sessionDir": relative }).to_string(),
            )
            .expect("settings");
        }

        let mut list_args = vec!["sessions", "list"];
        if let Some(dir) = session_dir_arg {
            list_args.extend(["--session-dir", dir]);
        }
        let mut command = root.command(&list_args, "work");
        if let Some(dir) = env_dir {
            command.env("OVO_CODING_AGENT_SESSION_DIR", dir);
        }
        let output = command.output().expect("run list");
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert_eq!(output.status.code(), Some(0), "{input:?} stderr: {stderr}");
        let first_column = stdout
            .lines()
            .next()
            .and_then(|line| line.split('\t').next());
        assert_eq!(
            first_column,
            Some(path.to_string_lossy().as_ref()),
            "{input:?} stdout: {stdout}"
        );

        let bin = no_trash_bin(&root);
        let mut delete_args = vec!["sessions", "delete", "dddd5555aaaa"];
        if let Some(dir) = session_dir_arg {
            delete_args.extend(["--session-dir", dir]);
        }
        let mut command = root.command(&delete_args, "work");
        command.env("PATH", &bin);
        if let Some(dir) = env_dir {
            command.env("OVO_CODING_AGENT_SESSION_DIR", dir);
        }
        let output = command.output().expect("run delete");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "Session deleted\n",
            "{input:?} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!path.exists(), "{input:?} file gone");
        assert!(
            !root.root.join("external").join("saved").exists(),
            "{input:?} symlink target untouched"
        );
    }
}

#[test]
/// parity: CLI-SESSIONS
fn list_empty_prints_nothing_and_exits_zero() {
    let root = Root::new();
    let (stdout, stderr, code) = root.run(&["sessions", "list"], "work");
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.is_empty(), "stdout: {stdout}");
}

#[test]
/// parity: CLI-SESSIONS
fn sessions_without_action_prints_usage() {
    let root = Root::new();
    let (_, stderr, code) = root.run(&["sessions"], "work");
    assert_eq!(code, 1);
    assert!(stderr.contains("Usage: ovo sessions"), "stderr: {stderr}");
    let (_, stderr, code) = root.run(&["sessions", "bogus"], "work");
    assert_eq!(code, 1);
    assert!(stderr.contains("Usage: ovo sessions"), "stderr: {stderr}");
}

#[test]
/// parity: CLI-SESSIONS
fn list_unknown_option_is_rejected() {
    let root = Root::new();
    let (_, stderr, code) = root.run(&["sessions", "list", "--bogus"], "work");
    assert_eq!(code, 1);
    assert_eq!(stderr.trim(), "Unknown option: --bogus", "stderr: {stderr}");
}

fn write_deletable(root: &Root) -> PathBuf {
    let work = root.root.join("work");
    let work_dir = session_dir(root, &work);
    write_session(
        &work_dir,
        "dddd4444aaaa",
        &work.to_string_lossy(),
        1_767_323_045_000,
        "delete me",
    )
}

fn no_trash_bin(root: &Root) -> PathBuf {
    let bin = root.root.join("empty-bin");
    std::fs::create_dir_all(&bin).expect("bin");
    bin
}

#[test]
/// parity: CLI-SESSIONS
fn delete_by_full_id_prefix_and_path() {
    for (selector, kind) in [("dddd4444aaaa", "full id"), ("dddd4444", "id prefix")] {
        let root = Root::new();
        let path = write_deletable(&root);
        let bin = no_trash_bin(&root);
        let mut command = root.command(&["sessions", "delete", selector], "work");
        command.env("PATH", &bin);
        let output = command.output().expect("run");
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert_eq!(stdout, "Session deleted\n", "{kind}");
        assert!(!path.exists(), "{kind}: file gone");
    }
    // By path.
    let root = Root::new();
    let path = write_deletable(&root);
    let bin = no_trash_bin(&root);
    let arg = path.to_string_lossy().into_owned();
    let mut command = root.command(&["sessions", "delete", &arg], "work");
    command.env("PATH", &bin);
    let output = command.output().expect("run");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "Session deleted\n",
        "by path"
    );
    assert!(!path.exists());
}

#[test]
/// parity: CLI-SESSIONS
fn delete_not_found_is_exit_one() {
    let root = Root::new();
    let bin = no_trash_bin(&root);
    let mut command = root.command(&["sessions", "delete", "ffff9999"], "work");
    command.env("PATH", &bin);
    let output = command.output().expect("run");
    assert_eq!(output.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("No session found matching 'ffff9999'"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
/// parity: CLI-SESSIONS
fn delete_through_fake_trash_reports_trash() {
    let root = Root::new();
    let path = write_deletable(&root);
    let bin = root.root.join("bin");
    let trash_dest = root.root.join("trash-dest");
    std::fs::create_dir_all(&bin).expect("bin");
    std::fs::create_dir_all(&trash_dest).expect("dest");
    std::fs::write(
        bin.join("trash"),
        "#!/bin/sh\n/bin/mv \"$1\" \"$FAKE_TRASH_DEST/\"\n",
    )
    .expect("trash script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(bin.join("trash"), std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
    }
    let mut command = root.command(&["sessions", "delete", "dddd4444aaaa"], "work");
    command
        .env("PATH", &bin)
        .env("FAKE_TRASH_DEST", &trash_dest);
    let output = command.output().expect("run");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "Session moved to trash\n",
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!path.exists(), "moved away");
    assert!(
        std::fs::read_dir(&trash_dest).expect("dest").count() == 1,
        "trash dest has the file"
    );
}

#[cfg(unix)]
#[test]
/// parity: CLI-SESSIONS
fn delete_failure_reports_io_error_and_hint() {
    use std::os::unix::fs::PermissionsExt as _;
    let root = Root::new();
    let path = write_deletable(&root);
    let bin = no_trash_bin(&root);
    // Read-only parent directory: unlink fails with EACCES.
    let parent = path.parent().expect("parent").to_path_buf();
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555)).expect("chmod");
    let mut command = root.command(&["sessions", "delete", "dddd4444aaaa"], "work");
    command.env("PATH", &bin);
    let output = command.output().expect("run");
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).expect("restore");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(1), "stdout+stderr: {stderr}");
    assert!(
        stderr.starts_with("Failed to delete: EACCES: permission denied, unlink '"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("(trash: "), "hint present: {stderr}");
}
