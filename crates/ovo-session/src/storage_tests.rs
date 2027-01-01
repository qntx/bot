// Ported from earendil-works/pi packages/coding-agent/test/session-manager/file-operations.test.ts (MIT).
//! Storage unit tests over tempdirs: lazy flush, append-only writes,
//! rollback, initialization, repair, fork, discovery, and listing.

#![expect(clippy::indexing_slicing, reason = "test code asserts freely")]
use std::fs;
use std::sync::Arc;

use serde_json::json;

use crate::session::{AppendError, NewEntry};
use crate::sources::Sources;
use crate::storage::{CreateOptions, ForkOptions, OpenCwd, OpenOptions, SessionStore};
use crate::test_support::{TestSources, user};

fn store(dir: &std::path::Path) -> (SessionStore, Arc<TestSources>) {
    let sources = TestSources::start(1_735_689_600_000);
    let dyn_sources: Arc<dyn Sources> = Arc::<TestSources>::clone(&sources);
    (SessionStore::new(dir.to_path_buf(), dyn_sources), sources)
}

fn append_user(manager: &mut crate::storage::SessionManager, text: &str) {
    manager.append(NewEntry::Message(user(text))).unwrap();
}

fn read_file(path: &std::path::Path) -> String {
    fs::read_to_string(path).unwrap()
}

const CRASH_OUTPUT: &str = "OVO_SESSION_CRASH_BEFORE_RENAME";

// In the isolated child, stop after syncing the sibling without running Drop.
#[expect(
    clippy::disallowed_methods,
    clippy::exit,
    reason = "simulate process death at the commit boundary without running destructors"
)]
pub(crate) fn interrupt_export(output: &std::path::Path) {
    if std::env::var_os(CRASH_OUTPUT).as_deref() == Some(output.as_os_str()) {
        std::process::exit(77);
    }
}

#[test]
fn export_crash_before_rename_keeps_previous_output() {
    let create = |root: &std::path::Path| {
        let (store, _) = store(root);
        store
            .create(
                root.to_str().unwrap(),
                CreateOptions {
                    session_dir: Some(root.to_owned()),
                    ..Default::default()
                },
            )
            .unwrap()
    };
    if let Some(output) = std::env::var_os(CRASH_OUTPUT) {
        let output = std::path::Path::new(&output);
        let root = output.parent().unwrap();
        let manager = create(root);
        manager
            .export_jsonl(root, root, Some(output), |_, _| Vec::new())
            .unwrap();
        return;
    }

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let output = root.join("previous.jsonl");
    fs::write(&output, b"previous").unwrap();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "storage_tests::export_crash_before_rename_keeps_previous_output",
        ])
        .env(CRASH_OUTPUT, &output)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(77));
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let mut staged = fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| *path != output);
    let sibling = staged.next().unwrap();
    assert!(staged.next().is_none());
    let expected = create(root);
    assert_eq!(expected.session().cwd(), root.to_str().unwrap());
    assert_eq!(read_file(&sibling), expected.session().to_jsonl().unwrap());
}

#[test]
fn failed_branch_keeps_original_manager() {
    for occupied in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let (original, _) = store(temp.path());
        let mut created = original
            .create(
                "/repo",
                CreateOptions {
                    id: Some("original".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        let root = created.append(NewEntry::Message(user("root"))).unwrap();
        let leaf = created.append(NewEntry::Message(user("leaf"))).unwrap();
        let file = created.session_file().unwrap();
        let before = read_file(file);
        let dir = temp.path().join("branch");
        let options = OpenOptions {
            session_dir: Some(dir.clone()),
            ..Default::default()
        };
        // Independent deterministic sources select the same branch destination.
        let blocker = if occupied {
            let mut other = store(temp.path()).0.open(file, options.clone()).unwrap();
            other.create_branched_session(&leaf).unwrap().unwrap()
        } else {
            fs::write(&dir, "not a directory").unwrap();
            dir
        };
        let blocked_bytes = read_file(&blocker);
        let mut manager = store(temp.path()).0.open(file, options).unwrap();
        assert!(matches!(
            manager.create_branched_session(&root),
            Err(crate::storage::CreateBranchedSessionError::Write { .. })
        ));
        assert_eq!(read_file(&blocker), blocked_bytes);
        assert_eq!(
            manager.session().session_id(),
            created.session().session_id()
        );
        assert_eq!(manager.session().leaf_id(), Some(leaf.as_str()));
        assert_eq!(manager.session_file(), Some(file));
        assert_eq!(manager.session().to_jsonl().unwrap(), before);
        assert_eq!(read_file(file), before);
        append_user(&mut manager, "after");
        let reopened = original.open(file, OpenOptions::default()).unwrap();
        assert_eq!(
            reopened.session().leaf_entry().unwrap().parent_id(),
            Some(leaf.as_str())
        );
    }
}

#[test]
fn removed_flushed_file_is_not_recreated() {
    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let mut manager = store.create("/repo", CreateOptions::default()).unwrap();
    let target = manager.append(NewEntry::Message(user("first"))).unwrap();
    let label = |value| NewEntry::Label {
        target_id: target.clone(),
        label: value,
    };
    let leaf = manager.append(label(Some("keep".to_owned()))).unwrap();
    let path = manager.session_file().unwrap().to_path_buf();
    let moved = temp.path().join("moved");
    let before = read_file(&path);
    fs::rename(&path, &moved).unwrap();
    assert!(
        matches!(manager.append(label(None)), Err(AppendError::Write { source, .. }) if source.kind() == std::io::ErrorKind::NotFound)
    );
    assert!(!path.exists());
    assert_eq!(read_file(&moved), before);
    assert_eq!(manager.session().entry_count(), 2);
    assert_eq!(manager.session().leaf_id(), Some(leaf.as_str()));
    assert!(manager.session().entry(&leaf).is_some());
    assert_eq!(manager.session().label(&target), Some("keep"));
    assert_eq!(manager.session().to_jsonl().unwrap(), before);
    fs::rename(&moved, &path).unwrap();
    append_user(&mut manager, "after restore");
    assert_eq!(read_file(&path), manager.session().to_jsonl().unwrap());
}

thread_local! {
    static FAIL_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn fault_writer(file: &mut fs::File) -> impl std::io::Write + '_ {
    struct Limited<'a> {
        file: &'a mut fs::File,
        remaining: Option<usize>,
    }
    impl std::io::Write for Limited<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let Some(left) = &mut self.remaining else {
                return self.file.write(bytes);
            };
            if *left == 0 {
                return Err(std::io::ErrorKind::StorageFull.into());
            }
            let n = self.file.write(&bytes[..bytes.len().min(*left)])?;
            *left -= n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.file.flush()
        }
    }
    Limited {
        file,
        remaining: FAIL_AFTER.take(),
    }
}

#[test]
fn short_write_requires_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let make = || {
        let (store, _) = store(temp.path());
        let mut manager = store.create("/repo", CreateOptions::default()).unwrap();
        append_user(&mut manager, "first");
        (store, manager)
    };
    let (_, mut control) = make();
    let file = control.session_file().unwrap().to_path_buf();
    let prefix = fs::read(&file).unwrap();
    let leaf = control.session().leaf_id().unwrap().to_owned();
    let attempted = control.append(NewEntry::Message(user("cut 🐈"))).unwrap();
    let full = fs::read(&file).unwrap();
    let record = &full[prefix.len()..];
    for cut in 0..record.len() {
        fs::remove_file(&file).unwrap();
        let (store, mut manager) = make();
        FAIL_AFTER.set(Some(cut));
        let failure = manager
            .append(NewEntry::Message(user("cut 🐈")))
            .unwrap_err();
        assert!(
            matches!(failure, AppendError::Write { source, .. } if source.kind() == std::io::ErrorKind::StorageFull && source.to_string().contains("reopen") == (cut > 0)),
            "cut {cut}"
        );
        let partial = &full[..prefix.len() + cut];
        assert_eq!(fs::read(&file).unwrap(), partial);
        assert_eq!(manager.session().leaf_id(), Some(leaf.as_str()));
        assert!(manager.session().entry(&attempted).is_none());
        if cut == 0 {
            append_user(&mut manager, "safe retry");
            continue;
        }
        assert!(
            matches!(
                manager.append(NewEntry::Message(user("blocked"))),
                Err(AppendError::Write { .. })
            ),
            "cut {cut}"
        );
        assert_eq!(fs::read(&file).unwrap(), partial);
        assert!(manager.create_branched_session(&leaf).is_err());
        assert!(
            manager
                .new_session(crate::session::NewSessionOptions::default())
                .is_err()
        );
        assert!(
            manager
                .export_jsonl(temp.path(), temp.path(), None, |_, _| Vec::new())
                .is_err()
        );
        let mut reopened = store.open(&file, OpenOptions::default()).unwrap();
        let parent = if cut == record.len() - 1 {
            &attempted
        } else {
            &leaf
        };
        assert_eq!(reopened.session().leaf_id(), Some(parent.as_str()));
        let after = reopened.append(NewEntry::Message(user("after"))).unwrap();
        let saved = store.open(&file, OpenOptions::default()).unwrap();
        assert_eq!(
            saved.session().entry(&after).unwrap().parent_id(),
            Some(parent.as_str())
        );
        assert_eq!(fs::read(&file).unwrap()[partial.len()], b'\n');
    }
}

#[test]
fn failed_first_flush_never_publishes_prefix() {
    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let mut manager = store.create("/repo", CreateOptions::default()).unwrap();
    let file = manager.session_file().unwrap().to_path_buf();
    manager
        .append(NewEntry::SessionInfo {
            name: "setup".to_owned(),
        })
        .unwrap();
    let setup = manager.session().to_jsonl().unwrap();
    for cut in [0, 1, setup.len() - 1, setup.len(), setup.len() + 1] {
        FAIL_AFTER.set(Some(cut));
        assert!(
            matches!(manager.append(NewEntry::Message(user("first"))), Err(AppendError::Write { source, .. }) if source.kind() == std::io::ErrorKind::StorageFull)
        );
        assert!(!file.exists(), "published prefix at cut {cut}");
        assert_eq!(fs::read_dir(file.parent().unwrap()).unwrap().count(), 0);
        assert_eq!(manager.session().to_jsonl().unwrap(), setup);
    }
    fs::write(&file, "occupied").unwrap();
    assert!(manager.append(NewEntry::Message(user("first"))).is_err());
    assert_eq!(read_file(&file), "occupied");
    fs::remove_file(&file).unwrap();
    append_user(&mut manager, "first");
    assert_eq!(read_file(&file), manager.session().to_jsonl().unwrap());
}

mod flush {
    use super::*;

    #[test]
    fn file_is_written_only_with_conversation() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let mut manager = store
            .create(
                "/repo",
                CreateOptions {
                    session_dir: Some(temp.path().join("sessions-out")),
                    ..Default::default()
                },
            )
            .unwrap();
        let file = manager.session_file().unwrap().to_path_buf();
        assert!(!file.exists(), "no file before any entry");
        manager
            .append(NewEntry::ModelChange {
                provider: "p".to_owned(),
                model_id: "m".to_owned(),
            })
            .unwrap();
        assert!(!file.exists(), "setup entries alone do not flush");
        append_user(&mut manager, "hello");
        assert!(file.exists(), "user message flushes the file");
        let text = read_file(&file);
        assert!(
            text.contains("\"type\":\"model_change\""),
            "full history written"
        );
        assert!(text.contains("hello"));
    }

    #[test]
    fn appends_are_single_lines_after_flush() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let mut manager = store
            .create(
                "/repo",
                CreateOptions {
                    session_dir: Some(temp.path().join("s")),
                    ..Default::default()
                },
            )
            .unwrap();
        let file = manager.session_file().unwrap().to_path_buf();
        append_user(&mut manager, "one");
        let size = fs::metadata(&file).unwrap().len();
        append_user(&mut manager, "two");
        let text = read_file(&file);
        assert!(text.ends_with("}\n"));
        assert!(fs::metadata(&file).unwrap().len() > size);
        assert_eq!(text.lines().count(), 3);
    }

    #[cfg(unix)]
    #[test]
    fn failed_write_rolls_back_memory() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        let mut manager = store
            .create(
                "/repo",
                CreateOptions {
                    session_dir: Some(dir),
                    ..Default::default()
                },
            )
            .unwrap();
        let file = manager.session_file().unwrap().to_path_buf();
        append_user(&mut manager, "one");
        assert!(file.exists());
        // Make the file read-only: the next append write fails.
        fs::set_permissions(&file, fs::Permissions::from_mode(0o444)).unwrap();
        let leaf_before = manager.session().leaf_id().map(str::to_owned);
        let count_before = manager.session().entry_count();
        let result = manager.append(NewEntry::Message(user("two")));
        assert!(result.is_err(), "write must fail on a read-only file");
        assert_eq!(manager.session().leaf_id(), leaf_before.as_deref());
        assert_eq!(manager.session().entry_count(), count_before);
        fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
    }
}

#[test]
fn unsupported_unterminated_source_is_unchanged() {
    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let file = temp.path().join("source.jsonl");
    for version in [json!(2), json!(null), json!("3"), json!(false)] {
        let text =
            json!({"type":"session", "id":"s", "cwd":"/repo", "version":version}).to_string();
        fs::write(&file, &text).unwrap();
        assert!(matches!(
            store.open(&file, OpenOptions::default()),
            Err(crate::storage::OpenError::UnsupportedVersion { .. })
        ));
        assert_eq!(read_file(&file), text);
        assert!(matches!(
            store.fork_from(&file, "/other", ForkOptions::default()),
            Err(crate::storage::ForkError::UnsupportedVersion { .. })
        ));
        assert_eq!(read_file(&file), text);
    }
    let valid = r#"{"type":"session","id":"s","cwd":"/repo","version":3}"#;
    fs::write(&file, valid).unwrap();
    store
        .fork_from(&file, "/other", ForkOptions::default())
        .unwrap();
    assert_eq!(read_file(&file), format!("{valid}\n"));
}

mod open {
    use super::*;

    #[test]
    fn empty_file_is_initialized_with_header() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("empty.jsonl");
        fs::write(&file, "").unwrap();
        let manager = store
            .open(
                &file,
                OpenOptions {
                    cwd: OpenCwd::Override("/repo".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        let text = read_file(&file);
        assert!(text.starts_with("{\"type\":\"session\""));
        assert_eq!(manager.session().entry_count(), 0);
    }

    #[test]
    fn non_session_file_errors_and_preserves_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("bad.jsonl");
        fs::write(&file, "this is not a session\n").unwrap();
        let result = store.open(
            &file,
            OpenOptions {
                cwd: OpenCwd::Override("/repo".to_owned()),
                ..Default::default()
            },
        );
        assert!(result.is_err());
        assert_eq!(read_file(&file), "this is not a session\n");
    }

    #[test]
    fn unterminated_file_is_repaired() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("unterminated.jsonl");
        fs::write(
            &file,
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\",\"timestamp\":\"t\",\"cwd\":\"/repo\"}",
        )
        .unwrap();
        store.open(&file, OpenOptions::default()).unwrap();
        assert!(read_file(&file).ends_with('\n'));
    }

    #[test]
    fn unsupported_version_fails() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("v1.jsonl");
        fs::write(
            &file,
            "{\"type\":\"session\",\"id\":\"s\",\"timestamp\":\"t\",\"cwd\":\"/repo\"}\n",
        )
        .unwrap();
        let result = store.open(&file, OpenOptions::default());
        assert!(result.is_err());
    }

    #[test]
    fn missing_cwd_fails() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("nocwd.jsonl");
        fs::write(
            &file,
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\",\"timestamp\":\"t\"}\n",
        )
        .unwrap();
        let result = store.open(&file, OpenOptions::default());
        assert!(result.is_err());
    }

    #[cfg(unix)]
    #[test]
    fn opening_native_path_never_selects_lossy_sibling() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let literal = temp.path().join("run-\u{fffd}.jsonl");
        fs::write(&literal, "not a session").unwrap();
        for byte in 128..=255 {
            let mut name = b"run-".to_vec();
            name.push(byte);
            name.extend_from_slice(b".jsonl");
            let path = temp.path().join(OsStr::from_bytes(&name));
            let manager = store
                .open(
                    &path,
                    OpenOptions {
                        cwd: OpenCwd::Override("/repo".into()),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(manager.session_file(), Some(path.as_path()));
        }
        assert_eq!(fs::read_to_string(literal).unwrap(), "not a session");
    }

    #[test]
    fn missing_file_creates_unwritten_session() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let file = temp.path().join("fresh.jsonl");
        let manager = store
            .open(
                &file,
                OpenOptions {
                    cwd: OpenCwd::Override("/repo".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!file.exists());
        assert_eq!(manager.session_file(), Some(file.as_path()));
    }

    #[test]
    fn relative_path_fails() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let result = store.open(
            std::path::Path::new("relative.jsonl"),
            OpenOptions::default(),
        );
        assert!(result.is_err());
    }
}

mod fork {
    use super::*;

    #[test]
    fn fork_copies_lines_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        let mut manager = store
            .create(
                "/repo",
                CreateOptions {
                    session_dir: Some(dir),
                    ..Default::default()
                },
            )
            .unwrap();
        append_user(&mut manager, "one");
        append_user(&mut manager, "two");
        let source = manager.session_file().unwrap().to_path_buf();

        let fork_dir = temp.path().join("forks");
        let forked = store
            .fork_from(
                &source,
                "/other",
                ForkOptions {
                    session_dir: Some(fork_dir),
                    ..Default::default()
                },
            )
            .unwrap();
        let fork_file = forked.session_file().unwrap().to_path_buf();
        assert_ne!(fork_file, source);
        let source_text = read_file(&source);
        let source_lines: Vec<&str> = source_text.lines().collect();
        let fork_lines: Vec<String> = read_file(&fork_file).lines().map(str::to_owned).collect();
        // Header + same body lines in order.
        assert_eq!(fork_lines.len(), source_lines.len());
        assert!(fork_lines[0].contains("\"parentSession\""));
        assert!(fork_lines[0].contains("\"cwd\":\"/other\""));
        for (source_line, fork_line) in source_lines.iter().skip(1).zip(fork_lines.iter().skip(1)) {
            assert_eq!(source_line, fork_line);
        }
        assert_eq!(
            forked.session().entry_count(),
            manager.session().entry_count()
        );
    }

    #[test]
    fn fork_empty_source_fails() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let source = temp.path().join("empty.jsonl");
        fs::write(&source, "").unwrap();
        assert!(
            store
                .fork_from(&source, "/other", ForkOptions::default())
                .is_err()
        );
    }
}

#[test]
fn default_dir_collision_is_not_project_identity() {
    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let dir = store.default_session_dir("/a-b").unwrap();
    let mut original = store.create("/a-b", CreateOptions::default()).unwrap();
    append_user(&mut original, "original");
    let file = original.session_file().unwrap();
    let id = original.session().session_id();
    let text = read_file(file);
    let unterminated = text.trim_end();
    fs::write(file, unterminated).unwrap();
    for cwd in ["/a/b", "/a:b", "/a/./b"] {
        assert_eq!(store.default_session_dir(cwd).unwrap(), dir);
        for scope in [None, Some(dir.as_path())] {
            let recent = store.continue_recent(cwd, scope).unwrap();
            assert_eq!(recent.session().entry_count(), 0);
            assert_ne!(recent.session_file(), Some(file));
            assert!(store.find_by_id(cwd, id, scope).is_none());
            assert!(store.list(cwd, scope, None).unwrap().is_empty());
            assert_eq!(read_file(file), unterminated);
        }
    }
    assert_eq!(store.list_all(None, None).unwrap().len(), 1);
    assert_eq!(store.find_by_id("/./a-b", id, None).as_deref(), Some(file));
    assert_eq!(store.list("/a-b", None, None).unwrap().len(), 1);
    assert_eq!(
        store.continue_recent("/a-b", None).unwrap().session_file(),
        Some(file)
    );

    for cwd in [
        None,
        Some(json!(false)),
        Some(json!("")),
        Some(json!("relative")),
    ] {
        let mut header = json!({"type":"session", "version":3, "id":id});
        if let Some(value) = cwd {
            header["cwd"] = value;
        }
        let bytes = header.to_string();
        fs::write(file, &bytes).unwrap();
        assert_ne!(
            store.continue_recent("/a-b", None).unwrap().session_file(),
            Some(file)
        );
        assert!(store.find_by_id("/a-b", id, None).is_none());
        assert!(store.list("/a-b", None, None).unwrap().is_empty());
        assert_eq!(read_file(file), bytes);
    }
}

#[cfg(unix)]
#[test]
fn continue_checks_loaded_header_before_repair() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let (store, _) = store(root);
    // Native lookup follows the link before `..`; open resolves it lexically.
    // Give the header scan and the full load different files without timing a race.
    fs::create_dir_all(root.join("scan/child")).unwrap();
    std::os::unix::fs::symlink(root.join("scan/child"), root.join("link")).unwrap();
    let dir = root.join("link/..");
    let header = r#"{"type":"session","version":3,"id":"s","cwd":"/a-b"}"#;
    fs::write(dir.join("s.jsonl"), header).unwrap();
    let other = root.join("s.jsonl");
    let foreign = header.replace("/a-b", "/a/b");
    for bytes in [foreign.as_str(), ""] {
        fs::write(&other, bytes).unwrap();
        let recent = store.continue_recent("/a-b", Some(&dir)).unwrap();
        assert_eq!(read_file(&other), bytes);
        assert_ne!(recent.session().session_id(), "s");
        assert_ne!(recent.session_file(), Some(other.as_path()));
    }
}

mod discovery {
    use super::*;
    use crate::session::NewSessionOptions;

    fn session_with_file(
        store: &SessionStore,
        dir: &std::path::Path,
        cwd: &str,
    ) -> std::path::PathBuf {
        let mut manager = store
            .create(
                cwd,
                CreateOptions {
                    session_dir: Some(dir.to_path_buf()),
                    ..Default::default()
                },
            )
            .unwrap();
        append_user(&mut manager, "hello");
        manager.session_file().unwrap().to_path_buf()
    }

    #[test]
    fn find_by_id_and_cwd_filter() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        let file = session_with_file(&store, &dir, "/repo");
        let id = {
            let text = read_file(&file);
            let header: serde_json::Value =
                ovo_ai::json::from_str(text.lines().next().unwrap()).unwrap();
            header
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap()
                .to_owned()
        };
        let found = store.find_by_id("/repo", &id, Some(&dir));
        assert_eq!(found.as_deref(), Some(file.as_path()));
        // A custom dir applies the cwd filter: another cwd does not match.
        assert!(store.find_by_id("/other", &id, Some(&dir)).is_none());
    }

    #[test]
    fn continue_recent_picks_latest_matching() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        let file = session_with_file(&store, &dir, "/repo");
        let manager = store.continue_recent("/repo", Some(&dir)).unwrap();
        assert_eq!(manager.session_file(), Some(file.as_path()));
    }

    #[test]
    fn continue_recent_creates_when_empty() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        fs::create_dir_all(&dir).unwrap();
        let manager = store.continue_recent("/repo", Some(&dir)).unwrap();
        assert!(!manager.session_file().unwrap().exists());
    }

    #[test]
    fn list_returns_session_info() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        session_with_file(&store, &dir, "/repo");
        let sessions = store.list("/repo", Some(&dir), None).unwrap();
        assert_eq!(sessions.len(), 1);
        let info = &sessions[0];
        assert_eq!(info.cwd, "/repo");
        assert_eq!(info.message_count, 1);
        assert_eq!(info.first_message, "hello");
        assert_eq!(info.all_messages_text, "hello");
    }

    #[test]
    fn list_all_spans_directories_and_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let agent_dir = temp.path().join("agent");
        let (store, _) = store(&agent_dir);
        // Two encoded-cwd session dirs under agent/sessions.
        let one = agent_dir.join("sessions").join("--repo--");
        let two = agent_dir.join("sessions").join("--other--");
        fs::create_dir_all(&one).unwrap();
        fs::create_dir_all(&two).unwrap();
        session_with_file(&store, &one, "/repo");
        session_with_file(&store, &two, "/other");
        #[cfg(unix)]
        {
            // A symlinked session directory is followed; a broken one is skipped.
            let target = temp.path().join("elsewhere");
            fs::create_dir_all(&target).unwrap();
            session_with_file(&store, &target, "/elsewhere");
            std::os::unix::fs::symlink(&target, agent_dir.join("sessions").join("--linked--"))
                .unwrap();
            std::os::unix::fs::symlink(
                temp.path().join("missing"),
                agent_dir.join("sessions").join("--broken--"),
            )
            .unwrap();
        }
        let sessions = store.list_all(None, None).unwrap();
        #[cfg(unix)]
        assert_eq!(sessions.len(), 3);
        #[cfg(not(unix))]
        assert_eq!(sessions.len(), 2);
        // Sorted by modified descending.
        assert!(
            sessions
                .windows(2)
                .all(|pair| pair[0].modified >= pair[1].modified)
        );
    }

    #[test]
    fn list_progress_cancels() {
        let temp = tempfile::tempdir().unwrap();
        let (store, _) = store(temp.path());
        let dir = temp.path().join("s");
        for _ in 0..3 {
            session_with_file(&store, &dir, "/repo");
        }
        let mut callback =
            |_progress: crate::list::ListProgress<'_>| std::ops::ControlFlow::Break(());
        let mut callback_ref: &mut crate::list::ListProgressFn<'_> = &mut callback;
        let result = store.list("/repo", Some(&dir), Some(&mut callback_ref));
        assert!(result.is_err());
    }

    #[test]
    fn new_session_options_builder() {
        let options = NewSessionOptions::default()
            .with_id("abc")
            .with_parent_session("p");
        assert_eq!(options.id.as_deref(), Some("abc"));
        assert_eq!(options.parent_session.as_deref(), Some("p"));
    }
}

mod info_details {
    use super::*;

    #[test]
    fn build_info_extracts_names_and_text() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("s.jsonl");
        let lines = [
            json!({"type": "session", "version": 3, "id": "x", "timestamp": "2025-01-01T00:00:00.000Z", "cwd": "/repo"}),
            json!({"type": "session_info", "id": "i", "parentId": null, "timestamp": "t", "name": "  My session  "}),
            json!({"type": "message", "id": "m1", "parentId": null, "timestamp": "2025-01-01T00:00:01.000Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}], "timestamp": 1_735_689_601_000_i64}}),
        ];
        let body: Vec<String> = lines
            .iter()
            .map(|l| ovo_ai::json::to_string(l).unwrap())
            .collect();
        fs::write(&file, body.join("\n") + "\n").unwrap();
        let info = crate::list::build_session_info(&file, None).unwrap();
        assert_eq!(info.name.as_deref(), Some("My session"));
        assert_eq!(info.first_message, "hello world");
        assert_eq!(info.modified, 1_735_689_601_000);
        assert_eq!(info.created, Some(1_735_689_600_000));
    }

    #[test]
    fn non_object_first_line_is_not_a_session() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("n.jsonl");
        fs::write(
            &file,
            "5\n{\"type\":\"session\",\"version\":3,\"id\":\"x\",\"timestamp\":\"t\",\"cwd\":\"/repo\"}\n",
        )
        .unwrap();
        assert!(crate::list::build_session_info(&file, None).is_none());
        assert!(crate::list::read_session_header(&file).is_none());
    }

    #[test]
    fn malformed_lines_are_skipped_in_scan() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("m.jsonl");
        fs::write(
            &file,
            "\nnot json\n{\"type\":\"session\",\"version\":3,\"id\":\"x\",\"timestamp\":\"t\",\"cwd\":\"/repo\"}\n",
        )
        .unwrap();
        let header = crate::list::read_session_header(&file);
        assert!(header.is_some());
    }
}

// Session-directory semantics mirroring `file-operations.test.ts` describe
// "SessionManager session directory"; the session-dir/* vectors cover the same
// behavior end-to-end.
mod session_directory {
    use super::*;
    use crate::session::NewSessionOptions;

    fn canonical(path: &std::path::Path) -> std::path::PathBuf {
        path.canonicalize().unwrap()
    }

    #[test]
    fn open_with_cwd_override_uses_that_cwds_default_dir() {
        let temp = tempfile::tempdir().unwrap();
        let root = canonical(temp.path());
        let (store, _) = store(&root.join("agent"));
        let cwd_a = root.join("project-a");
        let cwd_b = root.join("project-b");
        fs::create_dir_all(&cwd_a).unwrap();
        fs::create_dir_all(&cwd_b).unwrap();
        let cwd_a = cwd_a.to_string_lossy().into_owned();
        let cwd_b = cwd_b.to_string_lossy().into_owned();

        let mut created = store.create(&cwd_a, CreateOptions::default()).unwrap();
        append_user(&mut created, "hello from a");
        let file_a = created.session_file().unwrap().to_path_buf();
        drop(created);

        let mut manager = store
            .open(
                &file_a,
                OpenOptions {
                    cwd: OpenCwd::Override(cwd_b.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
        let default_b = store.default_session_dir(&cwd_b).unwrap();
        assert_eq!(manager.session_dir(), Some(default_b.as_path()));
        assert!(manager.uses_default_session_dir());
        assert_eq!(manager.custom_session_dir(), None);

        manager.new_session(NewSessionOptions::default()).unwrap();
        append_user(&mut manager, "hello from b");
        let file_b = manager.session_file().unwrap().to_path_buf();
        assert_eq!(file_b.parent(), Some(default_b.as_path()));
        assert!(file_b.exists());
    }

    #[test]
    fn open_with_custom_session_dir() {
        let temp = tempfile::tempdir().unwrap();
        let root = canonical(temp.path());
        let (store, _) = store(&root.join("agent"));
        let cwd_a = root.join("project-a");
        let cwd_b = root.join("project-b");
        fs::create_dir_all(&cwd_a).unwrap();
        fs::create_dir_all(&cwd_b).unwrap();
        let cwd_b = cwd_b.to_string_lossy().into_owned();

        let mut created = store
            .create(&cwd_a.to_string_lossy(), CreateOptions::default())
            .unwrap();
        append_user(&mut created, "hello from a");
        let file_a = created.session_file().unwrap().to_path_buf();
        drop(created);

        let custom = root.join("custom-sessions");
        let manager = store
            .open(
                &file_a,
                OpenOptions {
                    session_dir: Some(custom.clone()),
                    cwd: OpenCwd::Override(cwd_b),
                },
            )
            .unwrap();
        assert_eq!(manager.session_dir(), Some(custom.as_path()));
        assert_eq!(manager.custom_session_dir(), Some(custom.as_path()));
        assert!(!manager.uses_default_session_dir());
    }

    #[test]
    fn create_with_default_dir_explicitly_counts_as_default() {
        let temp = tempfile::tempdir().unwrap();
        let root = canonical(temp.path());
        let (store, _) = store(&root.join("agent"));
        let cwd = root.join("project");
        fs::create_dir_all(&cwd).unwrap();
        let cwd = cwd.to_string_lossy().into_owned();
        let default = store.default_session_dir(&cwd).unwrap();
        let manager = store
            .create(
                &cwd,
                CreateOptions {
                    session_dir: Some(default),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(manager.uses_default_session_dir());
        assert_eq!(manager.custom_session_dir(), None);
    }

    #[test]
    fn directories_are_created_only_on_first_write() {
        let temp = tempfile::tempdir().unwrap();
        let root = canonical(temp.path());
        let (store, _) = store(&root.join("agent"));
        let sessions_root = root.join("agent").join("sessions");
        let cwd = root.join("project");
        fs::create_dir_all(&cwd).unwrap();
        let cwd_text = cwd.to_string_lossy().into_owned();

        let manager = store.create(&cwd_text, CreateOptions::default()).unwrap();
        assert!(
            !sessions_root.exists() || fs::read_dir(&sessions_root).unwrap().next().is_none(),
            "create alone makes no session directory"
        );
        drop(manager);

        // open of a file whose header cwd points at a missing directory.
        let missing = root.join("missing-project");
        let file = root.join("header.jsonl");
        let header = format!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"019b7caa-0846-7000-8000-000000000001\",\"timestamp\":\"2026-01-02T03:04:06.678Z\",\"cwd\":\"{missing_text}\"}}\n",
            missing_text = missing.to_string_lossy()
        );
        fs::write(&file, &header).unwrap();
        let mut opened = store.open(&file, OpenOptions::default()).unwrap();
        assert!(
            !sessions_root.exists() || fs::read_dir(&sessions_root).unwrap().next().is_none(),
            "open alone makes no session directory"
        );

        opened.new_session(NewSessionOptions::default()).unwrap();
        append_user(&mut opened, "first write");
        let written = opened.session_file().unwrap().to_path_buf();
        assert!(written.exists(), "the file exists after the first write");
        assert!(written.parent().unwrap().starts_with(&sessions_root));
    }
}

#[test]
fn list_progress_matches_unobserved() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let (store, _) = store(&agent_dir);
    let dir = agent_dir.join("sessions").join("--repo--");
    fs::create_dir_all(&dir).unwrap();

    for i in 0..101usize {
        let id = format!("s{i:03}");
        let cwd = if i < 96 { "/repo" } else { "/other" };
        let ts = 1_735_689_600_000_i64 + i64::try_from(i % 17).unwrap() * 1000;
        let header = json!({
            "type": "session",
            "version": 3,
            "id": id,
            "timestamp": crate::js::to_iso_string(ts),
            "cwd": cwd,
        });
        let msg = json!({
            "type": "message",
            "id": "m1",
            "parentId": null,
            "timestamp": crate::js::to_iso_string(ts),
            "message": {
                "role": "user",
                "content": "hi",
                "timestamp": ts,
            },
        });
        let body = format!(
            "{}\n{}\n",
            ovo_ai::json::to_string(&header).unwrap(),
            ovo_ai::json::to_string(&msg).unwrap()
        );
        let file = dir.join(format!("2026-01-01T00-00-00-000Z_{id}.jsonl"));
        fs::write(file, body).unwrap();
    }

    let unobserved = store.list("/repo", Some(&dir), None).unwrap();
    assert_eq!(unobserved.len(), 96);
    assert!(unobserved.iter().all(|info| info.cwd == "/repo"));
    assert!(unobserved.windows(2).all(|pair| {
        pair[0].modified > pair[1].modified
            || (pair[0].modified == pair[1].modified && pair[0].id > pair[1].id)
    }));
    check_list_progress(&unobserved, 10, Some("/repo"), |cb| {
        store.list("/repo", Some(&dir), cb)
    });

    let unobserved_all = store.list_all(None, None).unwrap();
    assert_eq!(unobserved_all.len(), 101);
    check_list_progress(&unobserved_all, 100, None, |cb| store.list_all(None, cb));
}

fn check_list_progress(
    unobserved: &[crate::list::SessionInfo],
    cadence: usize,
    expected_cwd: Option<&str>,
    run: impl Fn(
        Option<&mut crate::list::ListProgressFn<'_>>,
    ) -> Result<Vec<crate::list::SessionInfo>, crate::storage::ListError>,
) {
    use std::ops::ControlFlow;

    let mut calls = Vec::new();
    let mut final_partial_ids = Vec::new();
    let mut cb = |progress: crate::list::ListProgress<'_>| {
        calls.push((progress.loaded, progress.total, progress.partial.is_some()));
        let Some(slice) = progress.partial else {
            return ControlFlow::Continue(());
        };
        assert!(expected_cwd.is_none_or(|cwd| slice.iter().all(|info| info.cwd == cwd)));
        assert!(
            slice
                .windows(2)
                .all(|pair| pair[0].modified >= pair[1].modified)
        );
        if progress.loaded == progress.total {
            final_partial_ids = slice.iter().map(|info| info.id.clone()).collect();
        }
        ControlFlow::Continue(())
    };
    let mut cb_ref: &mut crate::list::ListProgressFn<'_> = &mut cb;
    let observed = run(Some(&mut cb_ref)).unwrap();
    drop(cb);
    assert_eq!(calls.len(), 101);
    for (idx, &(loaded, total, has_partial)) in calls.iter().enumerate() {
        let expected_loaded = idx + 1;
        assert_eq!(loaded, expected_loaded);
        assert_eq!(total, 101);
        assert_eq!(
            has_partial,
            expected_loaded == 1
                || expected_loaded.is_multiple_of(cadence)
                || expected_loaded == 101
        );
    }
    let observed_ids: Vec<String> = observed.iter().map(|info| info.id.clone()).collect();
    let unobserved_ids: Vec<String> = unobserved.iter().map(|info| info.id.clone()).collect();
    assert_eq!(final_partial_ids, observed_ids);
    assert_eq!(observed_ids, unobserved_ids);

    for break_at in [1usize, 2] {
        let mut seen = 0usize;
        let mut cancel_cb = |_progress: crate::list::ListProgress<'_>| {
            seen += 1;
            if seen == break_at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let mut cancel_cb_ref: &mut crate::list::ListProgressFn<'_> = &mut cancel_cb;
        assert!(matches!(
            run(Some(&mut cancel_cb_ref)),
            Err(crate::storage::ListError::Cancelled)
        ));
        assert_eq!(seen, break_at);
    }
}

#[test]
fn failed_label_write_preserves_order_and_leaf() {
    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let mut manager = store.create("/repo", CreateOptions::default()).unwrap();
    let first = manager.append(NewEntry::Message(user("first"))).unwrap();
    let second = manager.append(NewEntry::Message(user("second"))).unwrap();
    manager
        .append(NewEntry::Label {
            target_id: first.clone(),
            label: Some("alpha".to_owned()),
        })
        .unwrap();
    let leaf_before = manager
        .append(NewEntry::Label {
            target_id: second.clone(),
            label: Some("beta".to_owned()),
        })
        .unwrap();
    let count_before = manager.session().entry_count();
    let expected_order = vec![
        (first.clone(), "alpha".to_owned()),
        (second.clone(), "beta".to_owned()),
    ];
    let label_order = |session: &crate::session::Session, leaf: &str| {
        let branched = session.branched_session(leaf, None).unwrap();
        branched
            .entries()
            .filter(|entry| entry.entry_type() == Some("label"))
            .map(|entry| {
                (
                    entry
                        .as_map()
                        .get("targetId")
                        .and_then(serde_json::Value::as_str)
                        .unwrap()
                        .to_owned(),
                    entry
                        .as_map()
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        .unwrap()
                        .to_owned(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(label_order(manager.session(), &leaf_before), expected_order);

    for failed in [
        NewEntry::Label {
            target_id: first.clone(),
            label: None,
        },
        NewEntry::Label {
            target_id: first.clone(),
            label: Some("gamma".to_owned()),
        },
        NewEntry::Message(user("fail")),
    ] {
        FAIL_AFTER.set(Some(0));
        assert!(matches!(
            manager.append(failed),
            Err(AppendError::Write { source, .. }) if source.kind() == std::io::ErrorKind::StorageFull
        ));
        assert_eq!(manager.session().leaf_id(), Some(leaf_before.as_str()));
        assert_eq!(manager.session().entry_count(), count_before);
        assert_eq!(manager.session().label(&first), Some("alpha"));
        assert_eq!(manager.session().label(&second), Some("beta"));
        assert_eq!(label_order(manager.session(), &leaf_before), expected_order);
    }

    let after = manager.append(NewEntry::Message(user("after"))).unwrap();
    assert_eq!(
        manager.session().entry(&after).unwrap().parent_id(),
        Some(leaf_before.as_str())
    );
    assert_eq!(label_order(manager.session(), &after), expected_order);

    let mem_session = crate::session::Session::new(
        "/repo",
        crate::session::NewSessionOptions::default(),
        Arc::clone(store.sources()),
    )
    .unwrap();
    let mut mem_manager = crate::storage::SessionManager::in_memory(mem_session);
    let mem_target = mem_manager.append(NewEntry::Message(user("mem"))).unwrap();
    mem_manager
        .append(NewEntry::Label {
            target_id: mem_target.clone(),
            label: Some("tag".to_owned()),
        })
        .unwrap();
    assert_eq!(mem_manager.session().label(&mem_target), Some("tag"));
}

#[test]
fn exact_u64_usage_round_trips_across_reopen() {
    use ovo_agent::AgentMessage;
    use ovo_ai::types::usage::{Usage, UsageCost};
    use ovo_testkit::faux::{FauxMessageOptions, faux_assistant_message_with, faux_text};

    use crate::EntryKind;

    let temp = tempfile::tempdir().unwrap();
    let (store, _) = store(temp.path());
    let mut manager = store.create("/repo", CreateOptions::default()).unwrap();
    let usage = Usage {
        input: 10,
        output: 2,
        cache_read: 0,
        cache_write: 0,
        total_tokens: u64::MAX,
        cost: UsageCost {
            input: 1.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 1.0,
            ..UsageCost::default()
        },
        ..Usage::default()
    };
    let mut assistant_message =
        faux_assistant_message_with(vec![faux_text("ok")], &FauxMessageOptions::default());
    assistant_message.usage = usage;
    let assistant = AgentMessage::Assistant(Box::new(assistant_message));
    let msg_id = manager.append(NewEntry::Message(assistant)).unwrap();
    let usage_id = manager
        .append(NewEntry::Usage {
            kind: "cache_warm".to_owned(),
            provider: "faux".to_owned(),
            model: "faux-1".to_owned(),
            usage,
            note: None,
        })
        .unwrap();
    let compaction_id = manager
        .append(NewEntry::Compaction {
            summary: "s".to_owned(),
            first_kept_entry_id: None,
            tokens_before: u64::MAX,
            details: None,
            from_hook: Some(false),
            usage: Some(usage),
        })
        .unwrap();
    let branch_id = manager
        .append(NewEntry::BranchSummary {
            branch_from_id: Some(msg_id.clone()),
            summary: "b".to_owned(),
            details: None,
            from_hook: Some(false),
            usage: Some(usage),
        })
        .unwrap();
    let file = manager.session_file().unwrap().to_path_buf();
    drop(manager);

    let reopened = store.open(&file, OpenOptions::default()).unwrap();
    let session = reopened.session();
    assert!(matches!(
        session.entry(&msg_id).unwrap().kind().unwrap(),
        EntryKind::Message(AgentMessage::Assistant(message)) if message.usage.total_tokens == u64::MAX
    ));
    assert!(matches!(
        session.entry(&usage_id).unwrap().kind().unwrap(),
        EntryKind::Usage { usage: decoded, .. } if decoded.total_tokens == u64::MAX
    ));
    assert!(matches!(
        session.entry(&compaction_id).unwrap().kind().unwrap(),
        EntryKind::Compaction {
            tokens_before,
            usage: Some(decoded),
            ..
        } if tokens_before > 1e19
            && decoded.total_tokens == u64::MAX
            && decoded.input == 10
            && decoded.output == 2
    ));
    assert_eq!(
        session
            .entry(&compaction_id)
            .unwrap()
            .as_map()
            .get("tokensBefore")
            .and_then(serde_json::Value::as_u64),
        Some(u64::MAX)
    );
    assert!(matches!(
        session.entry(&branch_id).unwrap().kind().unwrap(),
        EntryKind::BranchSummary {
            usage: Some(decoded),
            ..
        } if decoded.total_tokens == u64::MAX
    ));
    let projected = session.build_session_projection();
    let projected_assistant = projected
        .messages
        .iter()
        .find_map(|message| match message.to_agent_message().unwrap() {
            AgentMessage::Assistant(message) => Some(message),
            _ => None,
        })
        .expect("projected assistant");
    assert_eq!(projected_assistant.usage.total_tokens, u64::MAX);
}
