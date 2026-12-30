//! `CLI-IMPORT-PI` — `ovo import-pi` through the real binary.

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::shadow_unrelated,
    clippy::panic,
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
            .prefix("ovo-import-pi-test-")
            .tempdir_in(temp_root)
            .expect("tempdir");
        let root = temp.path().to_path_buf();
        for dir in ["work", "home", "tmp", "agent", "pi-agent"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        Self { _temp: temp, root }
    }

    fn pi(&self) -> PathBuf {
        self.root.join("pi-agent")
    }

    fn ovo(&self) -> PathBuf {
        self.root.join("agent")
    }

    fn command(&self, program: &str) -> Command {
        let mut command = Command::new(program);
        command
            .current_dir(self.root.join("work"))
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", self.root.join("home"))
            .env("TMPDIR", self.root.join("tmp"))
            .env("TZ", "UTC")
            .env("OVO_CODING_AGENT_DIR", self.ovo())
            .env("PI_CODING_AGENT_DIR", self.pi())
            .env("OVO_PACKAGE_DIR", "/pi-package")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(&self, argv: &[&str]) -> (String, String, i32) {
        let output = self
            .command(env!("CARGO_BIN_EXE_ovo"))
            .args(argv)
            .output()
            .expect("run ovo");
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.code().unwrap_or(-1),
        )
    }
}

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

fn session_lines(id: &str, cwd: &str, text: &str, parent: Option<&str>) -> String {
    let mut header = serde_json::json!({
        "type": "session", "version": 3, "id": id,
        "timestamp": "2026-01-02T03:04:05.678Z", "cwd": cwd,
    });
    if let Some(parent) = parent {
        header["parentSession"] = serde_json::Value::from(parent);
    }
    let user = serde_json::json!({
        "type": "message", "id": "00000001", "parentId": null,
        "timestamp": "2026-01-02T03:04:05.678Z",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "timestamp": 1_767_323_045_000_i64,
        },
    });
    let assistant = serde_json::json!({
        "type": "message", "id": "00000002", "parentId": "00000001",
        "timestamp": "2026-01-02T03:04:05.678Z",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "pi answer"}],
            "api": "faux", "provider": "faux", "model": "faux-1",
            "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                      "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason": "stop", "timestamp": 1_767_323_045_678_i64,
        },
    });
    format!(
        "{}\n{}\n{}\n",
        ovo_ai::json::to_string(&header).expect("header"),
        ovo_ai::json::to_string(&user).expect("user"),
        ovo_ai::json::to_string(&assistant).expect("assistant")
    )
}

fn write_pi_tree(root: &Root) -> (PathBuf, PathBuf) {
    let pi = root.pi();
    let work = root.root.join("work");
    let other = root.root.join("other");
    std::fs::create_dir_all(&other).expect("other");
    // Legacy settings.
    std::fs::write(
        pi.join("settings.json"),
        r#"{"radiusIntroShown":true,"codemode":{"inlineBudget":3000},"queueMode":"all","websockets":true,"showCacheMissNotices":true}"#,
    )
    .expect("settings");
    std::fs::write(pi.join("models.json"), "{}\n").expect("models");
    // Prompts and skills.
    std::fs::create_dir_all(pi.join("prompts")).expect("prompts");
    std::fs::write(pi.join("prompts/review.md"), "review this\n").expect("prompt");
    std::fs::create_dir_all(pi.join("skills/reno")).expect("skill");
    std::fs::write(pi.join("skills/reno/SKILL.md"), "---\nname: reno\n---\n").expect("skill file");
    // Never imported.
    std::fs::write(pi.join("auth.json"), "{}").expect("auth");
    std::fs::write(pi.join("trust.json"), "{}").expect("trust");
    // Sessions in two cwd directories.
    let work_sessions = pi.join("sessions").join(encoded(&work));
    let other_sessions = pi.join("sessions").join(encoded(&other));
    std::fs::create_dir_all(&work_sessions).expect("work sessions");
    std::fs::create_dir_all(&other_sessions).expect("other sessions");
    let parent_file = work_sessions.join("2026-01-02T03-04-05-678Z_a1a1a1a1.jsonl");
    std::fs::write(
        &parent_file,
        session_lines("a1a1a1a1", &work.to_string_lossy(), "parent session", None),
    )
    .expect("parent session");
    let child_file = other_sessions.join("2026-01-02T03-04-05-678Z_b2b2b2b2.jsonl");
    std::fs::write(
        &child_file,
        session_lines(
            "b2b2b2b2",
            &other.to_string_lossy(),
            "forked session",
            Some(&parent_file.to_string_lossy()),
        ),
    )
    .expect("child session");
    // A symlink inside skills.
    #[cfg(unix)]
    std::os::unix::fs::symlink(pi.join("skills/reno/SKILL.md"), pi.join("skills/link.md"))
        .expect("symlink");
    (parent_file, child_file)
}

// Apple filesystems reject non-UTF-8 directory entries with EILSEQ.
#[cfg(all(unix, not(target_vendor = "apple")))]
#[test]
fn import_preserves_distinct_native_names() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    let root = Root::new();
    let prompts = root.pi().join("prompts");
    std::fs::create_dir(&prompts).expect("prompts");
    let raw = OsStr::from_bytes(b"name-\xff.md");
    let literal = "name-\u{fffd}.md";
    std::fs::write(prompts.join(raw), "raw").expect("native");
    std::fs::write(prompts.join(literal), "literal").expect("literal");
    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "{stderr}");
    let target = root.ovo().join("prompts");
    assert_eq!(std::fs::read(target.join(raw)).expect("native"), b"raw");
    assert_eq!(
        std::fs::read(target.join(literal)).expect("literal"),
        b"literal"
    );
}

#[cfg(all(unix, not(target_vendor = "apple")))]
#[test]
fn native_sessions_list_open_and_continue_by_identity() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    use ovo_session::{NewEntry, OpenOptions, SessionStore, SystemSources};

    let root = Root::new();
    let cwd = root.root.join("work").to_string_lossy().into_owned();
    let source = root.pi().join("sessions/shared");
    let dir = root.ovo().join("sessions/shared");
    std::fs::create_dir_all(&source).expect("sessions");
    let store = SessionStore::new(root.ovo(), std::sync::Arc::new(SystemSources));
    let files = [
        (OsStr::from_bytes(b"run-\xff.jsonl"), "aaaa"),
        (OsStr::new("run-\u{fffd}.jsonl"), "bbbb"),
    ];
    for (index, (name, id)) in files.iter().enumerate() {
        std::fs::write(source.join(name), session_lines(id, &cwd, id, None)).expect("input");
        let (_, stderr, code) = root.run(&["import-pi"]);
        assert_eq!(code, 0, "{stderr}");
        let (list, stderr, code) = root.run(&[
            "sessions",
            "list",
            "--session-dir",
            dir.to_str().expect("dir"),
        ]);
        assert_eq!(code, 0, "{stderr}");
        assert_eq!(list.lines().count(), index + 1);
        for (file, expected) in &files[..=index] {
            assert_eq!(
                list.lines()
                    .filter(|line| line.ends_with(*expected))
                    .count(),
                1
            );
            let resolved =
                ovo_host::resolve_session_arg(&store, &cwd, Some(&dir), expected).expect("resolve");
            let opened = store
                .open(&resolved.path, OpenOptions::default())
                .expect("open");
            let target = dir.join(file);
            assert_eq!(opened.session().session_id(), *expected);
            assert_eq!(opened.session_file(), Some(target.as_path()));
            // Make each candidate the most recent without depending on clock granularity.
            std::fs::File::open(&target)
                .expect("candidate")
                .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60))
                .expect("mtime");
            let mut recent = store.continue_recent(&cwd, Some(&dir)).expect("continue");
            assert_eq!(recent.session().session_id(), *expected);
            assert_eq!(recent.session_file(), Some(target.as_path()));
            let name = format!("saved-{index}-{expected}");
            recent
                .append(NewEntry::SessionInfo { name: name.clone() })
                .expect("append");
            assert!(
                std::fs::read_to_string(target)
                    .expect("target")
                    .contains(&name)
            );
        }
    }
}

#[test]
fn import_settings_preserves_exact_integers() {
    let root = Root::new();
    let values = [
        i64::MIN.to_string(),
        "-9007199254740993".to_owned(),
        "9007199254740993".to_owned(),
        i64::MAX.to_string(),
        u64::MAX.to_string(),
    ];
    let text = format!(
        r#"{{"queueMode":"all","extension":{{"ids":[{}]}}}}"#,
        values.join(",")
    );
    let source = root.pi().join("settings.json");
    std::fs::write(&source, &text).expect("settings");
    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "{stderr}");
    let target = root.ovo().join("settings.json");
    let migrated: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&target).expect("imported")).expect("json");
    assert_eq!(migrated["steeringMode"], "all");
    assert!(migrated.get("queueMode").is_none());
    let ids = migrated["extension"]["ids"].as_array().expect("ids");
    assert_eq!(
        ids.iter().map(ToString::to_string).collect::<Vec<_>>(),
        values
    );
    assert_eq!(std::fs::read_to_string(source).expect("source"), text);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        assert_eq!(
            target.metadata().expect("metadata").permissions().mode() & 0o077,
            0
        );
    }
}

#[cfg(unix)]
#[test]
fn partial_write_is_retryable() {
    use std::os::unix::fs::PermissionsExt as _;

    let root = Root::new();
    let bytes = vec![b'x'; 8192];
    std::fs::write(root.pi().join("models.json"), &bytes).expect("source");
    // Ignore SIGXFSZ so the second write returns EFBIG instead of killing ovo.
    let output = root
        .command("/bin/sh")
        .args([
            "-c",
            "trap '' XFSZ && ulimit -f 1 && exec \"$@\"",
            "sh",
            env!("CARGO_BIN_EXE_ovo"),
            "import-pi",
        ])
        .output()
        .expect("limited import");
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Failed: models.json:"));
    let target = root.ovo().join("models.json");
    assert!(!target.exists(), "partial destination left behind");
    assert_eq!(std::fs::read_dir(root.ovo()).expect("agent").count(), 0);
    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(std::fs::read(&target).expect("imported"), bytes);
    assert_eq!(
        target.metadata().expect("metadata").permissions().mode() & 0o077,
        0
    );
}

#[cfg(unix)]
#[test]
fn import_skips_existing_entries_before_read_and_at_publish() {
    let root = Root::new();
    std::fs::write(root.pi().join("settings.json"), "not JSON").expect("source");
    std::fs::write(root.ovo().join("settings.json"), "mine").expect("existing");
    std::fs::write(root.pi().join("models.json"), "{}").expect("models");
    // A dangling link is invisible to exists(), but occupies the name at publish.
    let link = root.ovo().join("models.json");
    std::os::unix::fs::symlink("missing", &link).expect("link");
    let (stdout, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        stdout,
        "Skipped settings.json (already exists)\nSkipped models.json (already exists)\n"
    );
    assert_eq!(
        std::fs::read(root.ovo().join("settings.json")).expect("unchanged"),
        b"mine"
    );
    assert_eq!(link.read_link().expect("unchanged"), Path::new("missing"));
    assert_eq!(std::fs::read_dir(root.ovo()).expect("agent").count(), 2);
}

#[test]
fn blocked_parent_is_failure() {
    let root = Root::new();
    std::fs::create_dir(root.pi().join("prompts")).expect("prompts");
    std::fs::write(root.pi().join("prompts/test.md"), "test").expect("prompt");
    let blocker = root.ovo().join("prompts");
    std::fs::write(&blocker, "mine").expect("blocker");
    let (stdout, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 1, "{stdout}");
    assert!(!stdout.contains("Skipped"));
    assert!(stderr.starts_with("Failed: prompts/test.md:"), "{stderr}");
    assert_eq!(std::fs::read(blocker).expect("blocker"), b"mine");
}

#[test]
/// parity: CLI-IMPORT-PI
fn import_pi_full_tree() {
    let root = Root::new();
    let (parent_file, _) = write_pi_tree(&root);
    // An existing destination file is skipped.
    std::fs::create_dir_all(root.ovo().join("prompts")).expect("dest prompts");
    std::fs::write(root.ovo().join("prompts/review.md"), "mine\n").expect("existing");

    let (stdout, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    let pos = |needle: &str| {
        lines
            .iter()
            .position(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("{needle} missing in {stdout}"))
    };
    // Walk order: settings.json, models.json, prompts/, sessions/, skills/.
    assert!(pos("Imported settings.json") < pos("Imported models.json"));
    assert!(pos("Imported models.json") < pos("prompts/review.md"));
    assert!(pos("prompts/review.md") < pos("sessions/"));
    assert!(pos("sessions/") < pos("skills/reno/SKILL.md"));
    assert!(stdout.contains("Skipped prompts/review.md (already exists)"));
    #[cfg(unix)]
    assert!(
        stdout.contains("Skipped skills/link.md (symlink)"),
        "stdout: {stdout}"
    );
    // Never imported.
    assert!(!root.ovo().join("auth.json").exists(), "auth not copied");
    assert!(!root.ovo().join("trust.json").exists(), "trust not copied");
    // Existing file untouched.
    assert_eq!(
        std::fs::read_to_string(root.ovo().join("prompts/review.md")).expect("read"),
        "mine\n"
    );
    // Settings migrated: exact bytes, key order, two-space indent.
    let expected = "{\n  \"radiusIntroShown\": true,\n  \"codemode\": {\n    \"inlineBudget\": 3000\n  },\n  \"steeringMode\": \"all\",\n  \"transport\": \"websocket\",\n  \"notices\": {\n    \"cacheMisses\": true,\n    \"cacheWarming\": true,\n    \"compactionCosts\": true,\n    \"reasoningDrops\": true\n  }\n}";
    assert_eq!(
        std::fs::read_to_string(root.ovo().join("settings.json")).expect("settings"),
        expected
    );
    // The forked session's parent is rewritten into the destination tree.
    let dest_sessions = root.ovo().join("sessions");
    let child_dest = dest_sessions
        .join(encoded(&root.root.join("other")))
        .join("2026-01-02T03-04-05-678Z_b2b2b2b2.jsonl");
    let child_text = std::fs::read_to_string(&child_dest).expect("child dest");
    let expected_parent = dest_sessions
        .join(encoded(&root.root.join("work")))
        .join("2026-01-02T03-04-05-678Z_a1a1a1a1.jsonl")
        .to_string_lossy()
        .into_owned();
    let first_line = child_text.lines().next().expect("header");
    assert!(
        first_line.contains(&format!("\"parentSession\":\"{expected_parent}\"")),
        "header: {first_line}\nexpected parent: {expected_parent}\nsource parent file: {}",
        parent_file.display()
    );
    assert!(
        !first_line.contains(root.pi().to_string_lossy().as_ref()),
        "no pi paths left: {first_line}"
    );
}

#[test]
/// parity: CLI-IMPORT-PI
fn import_pi_missing_source() {
    let root = Root::new();
    std::fs::remove_dir_all(root.pi()).expect("remove pi");
    let missing = root.pi();
    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 1);
    assert_eq!(
        stderr.trim(),
        format!("No pi agent directory at {}", missing.display()),
        "stderr: {stderr}"
    );
}

#[test]
/// parity: CLI-IMPORT-PI
fn import_pi_invalid_settings_fails_but_imports_the_rest() {
    let root = Root::new();
    std::fs::write(root.pi().join("settings.json"), "{not json").expect("settings");
    std::fs::write(root.pi().join("models.json"), "{}").expect("models");
    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 1, "exit 1 at the end");
    assert!(
        stderr.starts_with("Failed: settings.json: "),
        "stderr: {stderr}"
    );
    assert!(!root.ovo().join("settings.json").exists(), "not copied");
    assert!(root.ovo().join("models.json").exists(), "rest imported");
}

#[cfg(feature = "test-faux")]
fn faux_script(text: &str) -> String {
    let message = serde_json::json!({
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "api": "faux", "provider": "faux", "model": "faux-1",
        "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                  "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
        "stopReason": "stop", "timestamp": 1_767_323_045_678_i64,
    });
    serde_json::json!({
        "models": [{"id":"faux-1"}],
        "responses": [message],
    })
    .to_string()
}

#[test]
/// parity: CLI-IMPORT-PI
fn imported_session_is_listed_and_continues() {
    let root = Root::new();
    let work = root.root.join("work");
    let work_sessions = root.pi().join("sessions").join(encoded(&work));
    std::fs::create_dir_all(&work_sessions).expect("sessions");
    std::fs::write(
        work_sessions.join("2026-01-02T03-04-05-678Z_a1a1a1a1.jsonl"),
        session_lines(
            "a1a1a1a1",
            &work.to_string_lossy(),
            "imported question",
            None,
        ),
    )
    .expect("session");

    let (_, stderr, code) = root.run(&["import-pi"]);
    assert_eq!(code, 0, "stderr: {stderr}");

    // `ovo sessions list` in the imported cwd shows the session.
    let (stdout, stderr, code) = root.run(&["sessions", "list"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("a1a1a1a1"), "stdout: {stdout}");
    assert!(stdout.contains("imported question"), "stdout: {stdout}");

    let continued = root
        .ovo()
        .join("sessions")
        .join(encoded(&work))
        .join("2026-01-02T03-04-05-678Z_a1a1a1a1.jsonl");
    let store =
        ovo_session::SessionStore::new(root.ovo(), std::sync::Arc::new(ovo_session::SystemSources));
    let selected = store
        .continue_recent(&work.to_string_lossy(), None)
        .expect("continue imported session");
    assert_eq!(selected.session_file(), Some(continued.as_path()));
    assert_eq!(selected.session().session_id(), "a1a1a1a1");

    // Only the test-faux binary can execute the recorded provider turn.
    #[cfg(feature = "test-faux")]
    continue_with_faux(&root, &continued);
}

#[cfg(feature = "test-faux")]
fn continue_with_faux(root: &Root, continued: &Path) {
    let script = root.root.join("script.json");
    std::fs::write(&script, faux_script("continued answer")).expect("script");
    let log = root.root.join("requests.jsonl");
    let mut command = root.command(env!("CARGO_BIN_EXE_ovo"));
    command
        .args(["-p", "--continue", "follow up"])
        .env("OVO_TEST_FAUX_SCRIPT", &script)
        .env("OVO_TEST_FAUX_LOG", &log)
        .env("OVO_TEST_CLOCK_MS", "1767323045678");
    let output = command.output().expect("continue run");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert!(stdout.contains("continued answer"), "stdout: {stdout}");
    let text = std::fs::read_to_string(continued).expect("continued file");
    assert!(text.contains("follow up"), "new user message appended");
}
