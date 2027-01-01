//! `SESSION-EXPORT`: active-branch JSONL export, trailing-entry validation,
//! atomic publication and frozen upstream vectors.

// parity: SESSION-EXPORT

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use ovo_agent::AgentMessage;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::UserMessage;
use ovo_session::{
    BranchExportError, CreateOptions, Entry, NewEntry, NewSessionOptions, OpenOptions, Session,
    SessionManager, SessionStore, Sources,
};
use proptest::prelude::*;
use serde_json::{Map, Value};

const T0: i64 = 1_767_323_045_678;

struct ExportSources {
    now: AtomicI64,
    counter: AtomicU64,
}

impl ExportSources {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(T0),
            counter: AtomicU64::new(0),
        })
    }
}

impl Sources for ExportSources {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::SeqCst)
    }

    fn random_uuid(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        "019b7ca9-0000-7000-8000-000000000001".to_owned()
    }
}

fn user(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 0,
    })
}

fn append_user(session: &mut Session, text: &str) -> String {
    session
        .append(NewEntry::Message(user(text)))
        .expect("append user")
}

fn records(jsonl: &str) -> Vec<Value> {
    jsonl
        .lines()
        .map(|line| ovo_ai::json::from_str::<Value>(line).expect("valid record"))
        .collect()
}

fn fill_export_tokens(value: &Value, parent: Option<&str>, timestamp: &str) -> Value {
    match value {
        Value::String(text) if text == "$parentId" => {
            parent.map_or(Value::Null, |parent| Value::String(parent.to_owned()))
        }
        Value::String(text) if text == "$timestamp" => Value::String(timestamp.to_owned()),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| fill_export_tokens(item, parent, timestamp))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, child)| (key.clone(), fill_export_tokens(child, parent, timestamp)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn assert_upstream_vector(case: &Value) {
    let name = case["name"].as_str().expect("vector case name");
    let input = case["input"].as_object().expect("vector input");
    let records = input["records"].as_array().expect("vector records").clone();
    let cwd = input["cwd"].as_str().expect("vector cwd");
    let session = Session::from_records(
        cwd,
        NewSessionOptions::default(),
        records,
        ExportSources::new(),
    )
    .unwrap_or_else(|error| panic!("{name}: load records: {error}"));
    let trailing = input["trailing"]
        .as_array()
        .expect("vector trailing")
        .clone();
    let actual = session
        .serialize_branch(move |parent, timestamp| {
            trailing
                .iter()
                .map(|entry| match fill_export_tokens(entry, parent, timestamp) {
                    Value::Object(map) => Entry::from_map(map),
                    _ => panic!("trailing entry is not an object"),
                })
                .collect()
        })
        .unwrap_or_else(|error| panic!("{name}: serialize: {error}"));
    let expected = case["expected"]["jsonl"]
        .as_str()
        .expect("vector expected jsonl");
    assert_eq!(actual, expected, "{name}");
}

fn trailing_entry(id: &str, parent: Option<&str>, timestamp: &str) -> Entry {
    let mut map = Map::new();
    map.insert("type".to_owned(), Value::String("custom".to_owned()));
    map.insert(
        "customType".to_owned(),
        Value::String("export.test".to_owned()),
    );
    map.insert("id".to_owned(), Value::String(id.to_owned()));
    map.insert(
        "parentId".to_owned(),
        parent.map_or(Value::Null, |parent| Value::String(parent.to_owned())),
    );
    map.insert("timestamp".to_owned(), Value::String(timestamp.to_owned()));
    Entry::from_map(map)
}

fn assert_private_error(mut error: &dyn std::error::Error, marker: &str) {
    loop {
        assert!(
            !format!("{error:?}").contains(marker),
            "Debug exposed input"
        );
        assert!(!error.to_string().contains(marker), "Display exposed input");
        let Some(source) = error.source() else {
            break;
        };
        error = source;
    }
}

#[test]
fn branch_export_round_trips() {
    use ovo_session::InvalidTrailingEntry;

    let temp = tempfile::tempdir().expect("tempdir");
    let project = temp.path().to_str().unwrap();
    let sources = ExportSources::new();
    let mut session = Session::new(
        project,
        NewSessionOptions::default().with_id("export-session"),
        sources,
    )
    .expect("new session");
    let root = append_user(&mut session, "root");
    let sibling = append_user(&mut session, "mainline sibling");
    session.branch(&root).expect("branch to root");
    let fork = append_user(&mut session, "fork child");
    let before = session.to_jsonl().expect("source jsonl");

    let exported = session
        .serialize_branch(|_parent, _timestamp| Vec::new())
        .expect("serialize branch");

    assert!(exported.ends_with('\n'));
    assert!(!exported.ends_with("\n\n"));
    let exported_records = records(&exported);
    assert_eq!(exported_records.len(), 3);
    assert_eq!(exported_records[0]["type"], "session");
    assert_eq!(exported_records[0]["version"], 3);
    assert_eq!(exported_records[0]["id"], "export-session");
    assert_eq!(exported_records[0]["timestamp"], "2026-01-02T03:04:05.678Z");
    assert_eq!(exported_records[0]["cwd"], project);
    assert!(exported_records[0].get("parentSession").is_none());
    assert_eq!(exported_records[1]["id"], root);
    assert_eq!(exported_records[1]["parentId"], Value::Null);
    assert_eq!(exported_records[2]["id"], fork);
    assert_eq!(exported_records[2]["parentId"], root);
    assert_ne!(exported_records[2]["id"], sibling);
    assert_eq!(session.to_jsonl().expect("source jsonl after"), before);

    let root_id = root.clone();
    let with_tail = session
        .serialize_branch(|parent, timestamp| {
            assert_eq!(parent, Some(fork.as_str()));
            vec![
                trailing_entry("tail-1", parent, timestamp),
                trailing_entry("tail-2", Some("tail-1"), timestamp),
            ]
        })
        .expect("serialize with trailing entry");
    let tailed_records = records(&with_tail);
    assert_eq!(tailed_records.len(), 5);
    assert_eq!(tailed_records[3]["id"], "tail-1");
    assert_eq!(tailed_records[3]["parentId"], fork);
    assert_eq!(tailed_records[4]["id"], "tail-2");
    assert_eq!(tailed_records[4]["parentId"], "tail-1");
    assert_eq!(session.to_jsonl().expect("source jsonl after tail"), before);

    let invalid_parent = session
        .serialize_branch(|_parent, timestamp| {
            vec![trailing_entry("bad-parent", Some("missing"), timestamp)]
        })
        .expect_err("wrong trailing parent is rejected");
    assert!(matches!(
        invalid_parent,
        BranchExportError::InvalidEntry {
            reason: InvalidTrailingEntry::WrongParent,
            ..
        }
    ));
    assert_eq!(
        session
            .to_jsonl()
            .expect("source jsonl after invalid parent"),
        before
    );

    let duplicate = session
        .serialize_branch(move |parent, timestamp| {
            vec![trailing_entry(&root_id, parent, timestamp)]
        })
        .expect_err("duplicate trailing id is rejected");
    assert_private_error(&duplicate, &root);
    assert!(matches!(
        duplicate,
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::DuplicateId,
        }
    ));
    assert_eq!(
        session.to_jsonl().expect("source jsonl after duplicate"),
        before
    );

    let invalid_shape = |mutate: fn(&mut Map<String, Value>)| {
        session
            .serialize_branch(|parent, timestamp| {
                let mut map = trailing_entry("bad-shape", parent, timestamp).into_map();
                mutate(&mut map);
                vec![Entry::from_map(map)]
            })
            .expect_err("malformed trailing entry is rejected")
    };
    assert!(matches!(
        invalid_shape(|map| {
            map.shift_remove("id");
        }),
        BranchExportError::InvalidEntry {
            reason: InvalidTrailingEntry::MissingId,
            ..
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.insert("id".to_owned(), Value::String(String::new()));
        }),
        BranchExportError::InvalidEntry {
            reason: InvalidTrailingEntry::MissingId,
            ..
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.insert("type".to_owned(), Value::String("session".to_owned()));
        }),
        BranchExportError::InvalidEntry {
            reason: InvalidTrailingEntry::SessionHeader,
            ..
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.shift_remove("parentId");
        }),
        BranchExportError::InvalidEntry {
            reason: InvalidTrailingEntry::WrongParent,
            ..
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.shift_remove("type");
        }),
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::Malformed(_),
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.shift_remove("timestamp");
        }),
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::MissingTimestamp,
        }
    ));
    assert!(matches!(
        invalid_shape(|map| {
            map.insert("type".to_owned(), Value::String("message".to_owned()));
        }),
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::Malformed(_),
        }
    ));
    const PROMPT: &str = "synthetic-export-prompt-73c1";
    let check_field = |error: BranchExportError, expected: (usize, &str, &str)| {
        assert_private_error(&error, PROMPT);
        let BranchExportError::InvalidEntry {
            index,
            reason:
                InvalidTrailingEntry::Malformed(ovo_session::EntryError::MalformedField {
                    entry_type,
                    field,
                    source: None,
                }),
        } = error
        else {
            panic!("expected a malformed field without a nested diagnostic");
        };
        assert_eq!((index, entry_type.as_str(), field), expected);
    };
    let malformed = invalid_shape(|map| {
        map.insert("type".into(), "compaction".into());
        map.insert("summary".into(), "summary".into());
        map.insert("firstKeptEntryId".into(), map["parentId"].clone());
        map.insert("tokensBefore".into(), 42.into());
        map.insert("systemMessage".into(), PROMPT.into());
    });
    check_field(malformed, (0, "compaction", "systemMessage"));
    assert_eq!(
        session
            .to_jsonl()
            .expect("source jsonl after malformed tails"),
        before
    );

    let empty = Session::new(
        project,
        NewSessionOptions::default().with_id("empty-export"),
        ExportSources::new(),
    )
    .expect("empty session");
    let empty_export = empty
        .serialize_branch(|parent, timestamp| {
            assert_eq!(parent, None);
            vec![trailing_entry("empty-tail", parent, timestamp)]
        })
        .expect("empty branch exports header and trailing entries");
    let empty_records = records(&empty_export);
    assert_eq!(empty_records.len(), 2);
    assert_eq!(empty_records[0]["id"], "empty-export");
    assert_eq!(empty_records[1]["parentId"], Value::Null);

    let cwd = temp.path().join("cwd");
    let home = temp.path().join("home");
    fs::create_dir_all(&cwd).expect("cwd");
    fs::create_dir_all(&home).expect("home");
    let session_dir = temp.path().join("sessions");
    let store = SessionStore::new(temp.path().join("agent"), ExportSources::new());
    let mut create = CreateOptions::default();
    create.session_dir = Some(session_dir.clone());
    create.id = Some("file-export".to_owned());
    let mut persisted = store
        .create(project, create)
        .expect("create persisted session");
    let persisted_root = persisted
        .append(NewEntry::Message(user("root")))
        .expect("append persisted root");
    let persisted_sibling = persisted
        .append(NewEntry::Message(user("mainline sibling")))
        .expect("append persisted sibling");
    persisted
        .branch(&persisted_root)
        .expect("branch persisted root");
    let persisted_fork = persisted
        .append(NewEntry::Message(user("fork child")))
        .expect("append persisted fork");
    let source_file = persisted
        .session_file()
        .expect("persisted source file")
        .to_path_buf();
    let source_before = fs::read(&source_file).expect("source bytes");

    let relative_output = Path::new("exports").join("branch.jsonl");
    let exported_path = persisted
        .export_jsonl(
            &cwd,
            &home,
            Some(&relative_output),
            |_parent, _timestamp| Vec::new(),
        )
        .expect("export persisted branch");
    assert_eq!(exported_path, cwd.join("exports").join("branch.jsonl"));
    assert!(exported_path.is_absolute());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&exported_path)
                .expect("export metadata")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let reopened = store
        .open(&exported_path, OpenOptions::default())
        .expect("reopen persisted export");
    let reopened_ids: Vec<String> = reopened
        .session()
        .branch_path(None)
        .iter()
        .filter_map(|entry| entry.id().map(str::to_owned))
        .collect();
    assert_eq!(
        reopened_ids,
        vec![persisted_root.clone(), persisted_fork.clone()]
    );
    drop(reopened);
    let restarted = store
        .open(&exported_path, OpenOptions::default())
        .expect("restart reopens complete export");
    assert_eq!(restarted.session().session_id(), "file-export");

    let first_export = fs::read(&exported_path).expect("first export bytes");
    let repeated_path = persisted
        .export_jsonl(
            &cwd,
            &home,
            Some(&relative_output),
            |_parent, _timestamp| Vec::new(),
        )
        .expect("repeat export");
    assert_eq!(repeated_path, exported_path);
    assert_eq!(
        fs::read(&exported_path).expect("repeated export bytes"),
        first_export
    );
    assert_eq!(
        records(&String::from_utf8(first_export).expect("utf8")).len(),
        3
    );
    assert_eq!(
        fs::read(&source_file).expect("source after repeated export"),
        source_before
    );

    let normalized_relative = Path::new("exports")
        .join("nested")
        .join("..")
        .join("normalized.jsonl");
    let normalized_path = persisted
        .export_jsonl(
            &cwd,
            &home,
            Some(&normalized_relative),
            |_parent, _timestamp| Vec::new(),
        )
        .expect("export normalized relative path");
    assert_eq!(
        normalized_path,
        cwd.join("exports").join("normalized.jsonl")
    );

    let memory_manager = SessionManager::in_memory(session);
    let tilde_output = Path::new("~").join("exports").join("memory.jsonl");
    let memory_path = memory_manager
        .export_jsonl(&cwd, &home, Some(&tilde_output), |_parent, _timestamp| {
            Vec::new()
        })
        .expect("export memory branch");
    assert_eq!(memory_path, home.join("exports").join("memory.jsonl"));
    let reopened_memory = store
        .open(&memory_path, OpenOptions::default())
        .expect("reopen memory export");
    let memory_ids: Vec<String> = reopened_memory
        .session()
        .branch_path(None)
        .iter()
        .filter_map(|entry| entry.id().map(str::to_owned))
        .collect();
    assert_eq!(memory_ids, vec![root.clone(), fork.clone()]);

    let default_path = persisted
        .export_jsonl(&cwd, &home, None, |_parent, _timestamp| Vec::new())
        .expect("default export path");
    assert_eq!(
        default_path,
        cwd.join("session-2026-01-02T03-04-05-678Z.jsonl")
    );

    persisted
        .branch(&persisted_sibling)
        .expect("switch to sibling");
    let switched_relative = Path::new("exports").join("switched.jsonl");
    let switched_path = persisted
        .export_jsonl(
            &cwd,
            &home,
            Some(&switched_relative),
            |_parent, _timestamp| Vec::new(),
        )
        .expect("export switched branch");
    let switched = store
        .open(&switched_path, OpenOptions::default())
        .expect("reopen switched export");
    let switched_ids: Vec<String> = switched
        .session()
        .branch_path(None)
        .iter()
        .filter_map(|entry| entry.id().map(str::to_owned))
        .collect();
    assert_eq!(
        switched_ids,
        vec![persisted_root.clone(), persisted_sibling.clone()]
    );
    persisted
        .branch(&persisted_fork)
        .expect("switch back to fork");

    let invalid_output = temp.path().join("invalid-tail.jsonl");
    fs::write(
        &invalid_output,
        b"previous
",
    )
    .expect("previous invalid output");
    let invalid_second = |id: &str, second_parent: &str| {
        let error = persisted
            .export_jsonl(&cwd, &home, Some(&invalid_output), |parent, timestamp| {
                vec![
                    trailing_entry("tail-1", parent, timestamp),
                    trailing_entry(id, Some(second_parent), timestamp),
                ]
            })
            .expect_err("invalid second tail");
        assert_eq!(fs::read(&invalid_output).unwrap(), b"previous\n");
        assert_eq!(
            persisted.session().to_jsonl().unwrap().as_bytes(),
            source_before
        );
        error
    };
    assert!(matches!(
        invalid_second("tail-2", "missing"),
        BranchExportError::InvalidEntry {
            index: 1,
            reason: InvalidTrailingEntry::WrongParent,
        }
    ));
    assert!(matches!(
        invalid_second("tail-1", "tail-1"),
        BranchExportError::InvalidEntry {
            index: 1,
            reason: InvalidTrailingEntry::DuplicateId,
        }
    ));
    let malformed_output = persisted
        .export_jsonl(&cwd, &home, Some(&invalid_output), |parent, timestamp| {
            let mut map = trailing_entry("bad-output-shape", parent, timestamp).into_map();
            map.insert("type".to_owned(), Value::String("message".to_owned()));
            vec![Entry::from_map(map)]
        })
        .expect_err("malformed output trailing entry is rejected");
    assert!(matches!(
        malformed_output,
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::Malformed(_),
        }
    ));
    let malformed_usage = persisted
        .export_jsonl(&cwd, &home, Some(&invalid_output), |parent, timestamp| {
            let mut map = trailing_entry("bad-usage", Some("tail-1"), timestamp).into_map();
            map.insert("type".into(), "branch_summary".into());
            map.insert("fromId".into(), "tail-1".into());
            map.insert("summary".into(), "summary".into());
            map.insert("usage".into(), PROMPT.into());
            vec![
                trailing_entry("tail-1", parent, timestamp),
                Entry::from_map(map),
            ]
        })
        .expect_err("malformed usage is rejected before publication");
    check_field(malformed_usage, (1, "branch_summary", "usage"));
    let missing_timestamp_output = persisted
        .export_jsonl(&cwd, &home, Some(&invalid_output), |parent, timestamp| {
            let mut map = trailing_entry("bad-output-time", parent, timestamp).into_map();
            map.shift_remove("timestamp");
            vec![Entry::from_map(map)]
        })
        .expect_err("timestampless output trailing entry is rejected");
    assert!(matches!(
        missing_timestamp_output,
        BranchExportError::InvalidEntry {
            index: 0,
            reason: InvalidTrailingEntry::MissingTimestamp,
        }
    ));
    assert_eq!(
        fs::read(&invalid_output).expect("invalid output preserved"),
        b"previous
"
    );

    let direct_alias = persisted
        .export_jsonl(&cwd, &home, Some(&source_file), |_parent, _timestamp| {
            Vec::new()
        })
        .expect_err("direct source alias is rejected");
    assert!(matches!(
        direct_alias,
        BranchExportError::SourceConflict { .. }
    ));
    #[cfg(unix)]
    {
        let symlink_alias = temp.path().join("source-alias.jsonl");
        std::os::unix::fs::symlink(&source_file, &symlink_alias).expect("source symlink");
        let symlink_conflict = persisted
            .export_jsonl(&cwd, &home, Some(&symlink_alias), |_parent, _timestamp| {
                Vec::new()
            })
            .expect_err("symlink source alias is rejected");
        assert!(matches!(
            symlink_conflict,
            BranchExportError::SourceConflict { .. }
        ));
        assert_eq!(
            fs::read(&source_file).expect("source after aliases"),
            source_before
        );

        let actual_dir = temp.path().join("actual");
        let nested_dir = actual_dir.join("nested");
        fs::create_dir_all(&nested_dir).expect("nested actual dir");
        let parent_link = temp.path().join("parent-link");
        std::os::unix::fs::symlink(&nested_dir, &parent_link).expect("parent symlink");
        let mut linked_options = CreateOptions::default();
        linked_options.session_dir = Some(parent_link.join(".."));
        linked_options.id = Some("linked-source".to_owned());
        let mut linked = store
            .create("/project", linked_options)
            .expect("create linked-dir session");
        linked
            .append(NewEntry::Message(user("linked root")))
            .expect("append linked root");
        let linked_source = linked
            .session_file()
            .expect("linked source file")
            .to_path_buf();
        let linked_before = fs::read(&linked_source).expect("linked source bytes");
        let canonical_alias =
            actual_dir.join(linked_source.file_name().expect("linked source file name"));
        let lexical_alias = linked
            .export_jsonl(
                &cwd,
                &home,
                Some(&canonical_alias),
                |_parent, _timestamp| Vec::new(),
            )
            .expect_err("lexically ambiguous source alias is rejected");
        assert!(matches!(
            lexical_alias,
            BranchExportError::SourceConflict { .. }
        ));
        assert_eq!(
            fs::read(&linked_source).expect("linked source after rejected export"),
            linked_before
        );
        linked
            .append(NewEntry::Message(user("after rejected alias")))
            .expect("append still writes the linked source");

        let unflushed_dir = temp.path().join("unflushed-real");
        fs::create_dir_all(&unflushed_dir).expect("unflushed session dir");
        let unflushed_link = temp.path().join("unflushed-link");
        std::os::unix::fs::symlink(&unflushed_dir, &unflushed_link).expect("unflushed dir symlink");
        let mut unflushed_options = CreateOptions::default();
        unflushed_options.session_dir = Some(unflushed_dir.clone());
        unflushed_options.id = Some("unflushed-source".to_owned());
        let mut unflushed = store
            .create("/project", unflushed_options)
            .expect("create unflushed session");
        let unflushed_source = unflushed
            .session_file()
            .expect("unflushed source path")
            .to_path_buf();
        assert!(!unflushed_source.exists());
        let unflushed_output = unflushed_link.join(
            unflushed_source
                .file_name()
                .expect("unflushed source file name"),
        );
        let unflushed_alias = unflushed
            .export_jsonl(
                &cwd,
                &home,
                Some(&unflushed_output),
                |_parent, _timestamp| Vec::new(),
            )
            .expect_err("missing source alias through its directory is rejected");
        assert!(matches!(
            unflushed_alias,
            BranchExportError::SourceConflict { .. }
        ));
        assert!(!unflushed_source.exists());
        unflushed
            .append(NewEntry::Message(user("first after rejected export")))
            .expect("first append still writes the reserved source");
        assert!(unflushed_source.is_file());

        {
            use std::os::unix::fs::PermissionsExt;
            let unreadable_output = temp.path().join("unreadable.jsonl");
            fs::write(
                &unreadable_output,
                b"previous
",
            )
            .expect("unreadable output");
            fs::set_permissions(&unreadable_output, fs::Permissions::from_mode(0o000))
                .expect("make output unreadable");
            if fs::File::open(&unreadable_output).is_err() {
                let failed = persisted.export_jsonl(
                    &cwd,
                    &home,
                    Some(&unreadable_output),
                    |_parent, _timestamp| Vec::new(),
                );
                fs::set_permissions(&unreadable_output, fs::Permissions::from_mode(0o600))
                    .expect("restore unreadable output");
                assert!(matches!(failed, Err(BranchExportError::Io { .. })));
                assert_eq!(
                    fs::read(&unreadable_output).expect("unreadable output bytes"),
                    b"previous
"
                );
            } else {
                fs::set_permissions(&unreadable_output, fs::Permissions::from_mode(0o600))
                    .expect("restore unreadable output");
            }
        }
    }
    let root_error = persisted
        .export_jsonl(&cwd, &home, cwd.ancestors().last(), |_, _| Vec::new())
        .expect_err("filesystem root is rejected as a destination");
    assert!(matches!(root_error, BranchExportError::Io { .. }));

    #[cfg(unix)]
    {
        let dangling_output = temp.path().join("dangling-output.jsonl");
        std::os::unix::fs::symlink(temp.path().join("missing-target"), &dangling_output)
            .expect("dangling output symlink");
        let dangling_error = persisted
            .export_jsonl(
                &cwd,
                &home,
                Some(&dangling_output),
                |_parent, _timestamp| Vec::new(),
            )
            .expect_err("dangling output symlink is rejected");
        assert!(matches!(dangling_error, BranchExportError::Io { .. }));
    }
    let directory_output = temp.path().join("destination-directory");
    fs::create_dir_all(&directory_output).expect("destination directory");
    let directory_error = persisted
        .export_jsonl(
            &cwd,
            &home,
            Some(&directory_output),
            |_parent, _timestamp| Vec::new(),
        )
        .expect_err("directory destination is rejected");
    assert!(matches!(directory_error, BranchExportError::Io { .. }));
    assert!(directory_output.is_dir());

    let blocked_parent = temp.path().join("not-a-directory");
    fs::write(&blocked_parent, "file").expect("blocking parent file");
    let blocked_output = blocked_parent.join("out.jsonl");
    #[cfg(unix)]
    {
        let blocked_link = temp.path().join("blocked-link");
        std::os::unix::fs::symlink(&blocked_output, &blocked_link).unwrap();
        assert!(matches!(
            persisted.export_jsonl(&cwd, &home, Some(&blocked_link), |_, _| Vec::new()),
            Err(BranchExportError::Io { .. })
        ));
    }
    let io_error = persisted
        .export_jsonl(&cwd, &home, Some(&blocked_output), |_parent, _timestamp| {
            Vec::new()
        })
        .expect_err("unwritable destination parent is rejected");
    assert!(matches!(io_error, BranchExportError::Io { .. }));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let protected_dir = temp.path().join("protected");
        fs::create_dir_all(&protected_dir).expect("protected dir");
        let protected_output = protected_dir.join("export.jsonl");
        fs::write(
            &protected_output,
            b"previous
",
        )
        .expect("previous output");
        fs::set_permissions(&protected_dir, fs::Permissions::from_mode(0o500))
            .expect("protect directory");
        let write_probe = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(protected_dir.join("probe"));
        if let Err(_probe_error) = write_probe {
            let failed = persisted.export_jsonl(
                &cwd,
                &home,
                Some(&protected_output),
                |_parent, _timestamp| Vec::new(),
            );
            fs::set_permissions(&protected_dir, fs::Permissions::from_mode(0o700))
                .expect("restore protected directory");
            assert!(matches!(failed, Err(BranchExportError::Io { .. })));
            assert_eq!(
                fs::read(&protected_output).expect("previous output after failure"),
                b"previous
"
            );
        } else {
            fs::set_permissions(&protected_dir, fs::Permissions::from_mode(0o700))
                .expect("restore protected directory");
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let rename_only_dir = temp.path().join("rename-only");
        fs::create_dir_all(&rename_only_dir).expect("rename-only dir");
        let rename_only_output = rename_only_dir.join("export.jsonl");
        fs::write(
            &rename_only_output,
            b"previous
",
        )
        .expect("rename-only previous output");
        fs::set_permissions(&rename_only_dir, fs::Permissions::from_mode(0o300))
            .expect("make directory rename-only");
        let renamed = persisted.export_jsonl(
            &cwd,
            &home,
            Some(&rename_only_output),
            |_parent, _timestamp| Vec::new(),
        );
        fs::set_permissions(&rename_only_dir, fs::Permissions::from_mode(0o700))
            .expect("restore rename-only directory");
        let renamed = renamed.expect("rename-only directory export succeeds");
        assert_eq!(renamed, rename_only_output);
        assert_ne!(
            fs::read(&renamed).expect("rename-only export bytes"),
            b"previous
"
        );
    }

    #[cfg(unix)]
    for case in crate::support::vector_cases("vectors/session/export.json") {
        assert_upstream_vector(&case);
    }
}

fn nested_entry(depth: usize, parent: Option<&str>) -> Entry {
    let mut entry = trailing_entry("nested", parent, "2026-01-02T03:04:05.678Z").into_map();
    let data = (0..depth).fold(Value::Null, |value, _| Value::Array(vec![value]));
    entry.insert("data".into(), data);
    Entry::from_map(entry)
}

#[test]
fn export_requires_readable_records() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let output = root.join("depth.jsonl");
    for depth in [126, 127] {
        for in_source in [false, true] {
            let mut entries = Vec::new();
            if in_source {
                entries.push(Value::Object(nested_entry(depth, None).into_map()));
            }
            let session = Session::from_records(
                root.to_str().unwrap(),
                NewSessionOptions::default(),
                entries,
                ExportSources::new(),
            )
            .unwrap();
            let manager = SessionManager::in_memory(session);
            fs::write(&output, "previous").unwrap();
            let result = manager.export_jsonl(root, root, Some(&output), |parent, stamp| {
                if in_source {
                    vec![trailing_entry("tail", parent, stamp)]
                } else {
                    vec![nested_entry(depth, parent)]
                }
            });
            if depth == 127 {
                assert!(
                    matches!(result, Err(BranchExportError::Json(_))),
                    "source={in_source}: {result:?}"
                );
                assert_eq!(fs::read(&output).unwrap(), b"previous");
            } else {
                let reopened = store
                    .open(&result.unwrap(), OpenOptions::default())
                    .unwrap();
                let path = reopened.session().branch_path(None);
                assert_eq!(path.len(), if in_source { 2 } else { 1 });
                assert_eq!(path[0].id(), Some("nested"));
            }
        }
    }
}

#[test]
fn export_respects_reader_reserved_keys() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path();
    let output = root.join("reserved.jsonl");
    for key in [
        "$serde_json::private::RawValue",
        "$serde_json::private::Number",
    ] {
        for data in [
            serde_json::json!({(key): false}),
            serde_json::json!([{"nested": {(key): "invalid"}}]),
            serde_json::json!({"first": true, (key): false}),
        ] {
            // Cargo can unify serde_json features through other workspace members.
            let encoded = ovo_ai::json::to_string(&data).expect("encode data");
            let expected = ovo_ai::json::from_str::<Value>(&encoded);
            for in_source in [true, false] {
                let session = Session::new(
                    root.to_str().expect("cwd"),
                    NewSessionOptions::default(),
                    ExportSources::new(),
                )
                .expect("session");
                let mut manager = SessionManager::in_memory(session);
                manager
                    .export_jsonl(root, root, Some(&output), |_, _| vec![])
                    .expect("previous export");
                let before = fs::read(&output).expect("previous bytes");
                if in_source {
                    manager
                        .append(NewEntry::Custom {
                            custom_type: "test".into(),
                            data: Some(data.clone()),
                        })
                        .expect("append custom");
                }
                let result = manager.export_jsonl(root, root, Some(&output), |parent, stamp| {
                    if in_source {
                        return vec![];
                    }
                    let mut tail = trailing_entry("tail", parent, stamp).into_map();
                    tail.insert("data".into(), data.clone());
                    vec![Entry::from_map(tail)]
                });
                let after = fs::read_to_string(&output).expect("read output");
                let records = ovo_session::parse_session_lines(&after);
                if let Ok(value) = &expected {
                    result.expect("readable export");
                    assert_eq!(records.len(), 2);
                    assert_eq!(&records[1]["data"], value);
                } else {
                    assert!(
                        matches!(result, Err(BranchExportError::Json(_))),
                        "{result:?}"
                    );
                    assert_eq!(after.as_bytes(), before);
                    assert_eq!(records.len(), 1);
                }
            }
        }
    }
}

#[test]
fn export_cannot_continue_an_empty_leaf_id() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let entry = trailing_entry("", None, "2026-01-02T03:04:05.678Z");
    let session = Session::from_records(
        root.to_str().unwrap(),
        NewSessionOptions::default(),
        vec![Value::Object(entry.into_map())],
        ExportSources::new(),
    )
    .unwrap();
    let manager = SessionManager::in_memory(session);
    let output = manager
        .export_jsonl(root, root, None, |_, _| Vec::new())
        .unwrap();
    let before = fs::read(&output).unwrap();
    let result = manager.export_jsonl(root, root, Some(&output), |parent, stamp| {
        assert_eq!(parent, Some(""));
        vec![trailing_entry("tail", parent, stamp)]
    });
    assert!(matches!(
        result,
        Err(BranchExportError::InvalidEntry {
            index: 0,
            reason: ovo_session::InvalidTrailingEntry::WrongParent
        })
    ));
    assert_eq!(fs::read(&output).unwrap(), before);
    let reopened = store.open(&output, OpenOptions::default()).unwrap();
    let path = reopened.session().branch_path(None);
    assert_eq!(path.len(), 1);
    assert_eq!(path[0].id(), Some(""));
}

#[test]
fn export_preserves_hard_links() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path();
    let store = SessionStore::new(cwd, ExportSources::new());
    let mut options = CreateOptions::default();
    options.session_dir = Some(cwd.to_owned());
    let mut manager = store.create(cwd.to_str().unwrap(), options).unwrap();
    manager.append(NewEntry::Message(user("before"))).unwrap();
    let file = manager.session_file().unwrap().to_owned();
    let alias = cwd.join("source-hard.jsonl");
    fs::hard_link(&file, &alias).unwrap();
    for output in [
        &alias,
        &alias.join("nested/copy.jsonl"),
        &file.join("copy.jsonl"),
    ] {
        assert!(
            matches!(
                manager.export_jsonl(cwd, cwd, Some(output), |_, _| Vec::new()),
                Err(BranchExportError::SourceConflict { .. })
            ),
            "{output:?}"
        );
    }
    manager.append(NewEntry::Message(user("after"))).unwrap();
    let expected = manager.session().to_jsonl().unwrap();
    let sibling = cwd.join("sibling.jsonl");
    manager
        .export_jsonl(cwd, cwd, Some(&sibling), |_, _| Vec::new())
        .unwrap();
    assert_eq!(fs::read_to_string(sibling).unwrap(), expected);
    for path in [file, alias] {
        let reopened = store.open(&path, OpenOptions::default()).unwrap();
        assert_eq!(reopened.session().to_jsonl().unwrap(), expected);
    }
}

#[cfg(windows)]
#[test]
fn export_does_not_inherit_directory_read_grants() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let dir = root.join("shared");
    fs::create_dir(&dir).unwrap();
    let status = std::process::Command::new("icacls.exe")
        .arg(&dir)
        .args(["/grant", "*S-1-1-0:(OI)(CI)R"])
        .status()
        .unwrap();
    assert!(status.success());
    let control = dir.join("control");
    fs::File::create_new(&control).unwrap();
    assert!(clack_private_fs::require_private_file(&control).is_err());
    let session = Session::new(
        root.to_str().unwrap(),
        NewSessionOptions::default(),
        ExportSources::new(),
    )
    .unwrap();
    let manager = SessionManager::in_memory(session);
    let output = dir.join("export.jsonl");
    for id in ["create", "replace"] {
        manager
            .export_jsonl(root, root, Some(&output), |parent, stamp| {
                vec![trailing_entry(id, parent, stamp)]
            })
            .unwrap();
        clack_private_fs::require_private_file(&output).unwrap();
        assert_eq!(records(&fs::read_to_string(&output).unwrap())[1]["id"], id);
    }
}

#[cfg(windows)]
#[test]
fn export_drive_relative_paths() {
    use std::path::{Component, Prefix};

    let process = std::env::current_dir().unwrap();
    let Some(Component::Prefix(prefix)) = process.components().next() else {
        panic!("expected Windows path prefix");
    };
    let Prefix::Disk(drive) = prefix.kind() else {
        panic!("test requires a local drive");
    };
    let temp = tempfile::tempdir_in(&process).unwrap();
    let cwd = temp.path().join("supplied");
    let session = Session::new(
        cwd.to_str().unwrap(),
        NewSessionOptions::default(),
        ExportSources::new(),
    )
    .unwrap();
    let expected = session.to_jsonl().unwrap();
    let manager = SessionManager::in_memory(session);
    let relative = Path::new(temp.path().file_name().unwrap()).join("branch.jsonl");
    let output = format!(
        "{}:{}",
        char::from(drive.to_ascii_lowercase()),
        relative.display()
    );
    let output = Path::new(&output);
    let published = manager
        .export_jsonl(&cwd, &cwd, Some(output), |_, _| Vec::new())
        .unwrap();
    assert_eq!(published, cwd.join(&relative));
    assert_eq!(fs::read_to_string(published).unwrap(), expected);
    assert!(!process.join(&relative).try_exists().unwrap());

    let other = Path::new(if drive == b'Z' {
        r"Y:\supplied"
    } else {
        r"Z:\supplied"
    });
    assert!(matches!(
        manager.export_jsonl(other, &cwd, Some(output), |_, _| Vec::new()),
        Err(BranchExportError::Io { .. })
    ));
    let verbatim = cwd.canonicalize().unwrap().join("literal.jsonl.");
    let literal = manager
        .export_jsonl(&cwd, &cwd, Some(&verbatim), |_, _| Vec::new())
        .unwrap();
    assert_eq!(literal, verbatim);
    assert_eq!(fs::read_to_string(&literal).unwrap(), expected);
    assert!(!cwd.join("literal.jsonl").try_exists().unwrap());

    let letter = char::from(drive);
    let drive_relative = format!("{letter}:base");
    let nested = format!("{letter}:{}", output.display());
    let embedded = format!(r"child\{}", output.display());
    let invalid_base = cwd.join(&embedded);
    for (base, request) in [
        (Path::new(&drive_relative), output),
        (Path::new(r"\supplied"), output),
        (Path::new("supplied"), output),
        (cwd.as_path(), Path::new(&nested)),
        (cwd.as_path(), Path::new(&embedded)),
        (invalid_base.as_path(), output),
    ] {
        let result = manager.export_jsonl(base, &cwd, Some(request), |_, _| Vec::new());
        assert!(
            matches!(result, Err(BranchExportError::Io { .. })),
            "{base:?}, {request:?}: {result:?}"
        );
        assert!(!process.join(&relative).try_exists().unwrap());
        assert!(!cwd.join("child").try_exists().unwrap());
    }
    let absolute = process.join(relative);
    assert!(!absolute.try_exists().unwrap());
    assert_eq!(
        manager
            .export_jsonl(other, &cwd, Some(&absolute), |_, _| Vec::new())
            .unwrap(),
        absolute
    );
    assert_eq!(fs::read_to_string(absolute).unwrap(), expected);
}

#[cfg(unix)]
fn install_links(root: &Path, links: &[(&str, &str)]) {
    if !links.is_empty() {
        fs::create_dir(root.join("real")).unwrap();
    }
    for (name, target) in links {
        let link = root.join(name);
        fs::create_dir(link.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(target, link).unwrap();
    }
}

fn can_coexist(source: &Path, output: &Path, links: &[(&str, &str)]) -> bool {
    let oracle = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    install_links(oracle.path(), links);
    #[cfg(not(unix))]
    assert!(links.is_empty());
    let source = oracle.path().join(source);
    let output = oracle.path().join(output);
    fs::create_dir_all(source.parent().unwrap()).unwrap();
    fs::File::create_new(source).unwrap();
    // Creating a file over an existing directory can report AccessDenied
    // on Windows. The directory's existence already proves the conflict.
    if output.is_dir() {
        return false;
    }
    match fs::create_dir_all(output.parent().unwrap()).and_then(|()| fs::File::create_new(output)) {
        Ok(_) => true,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::AlreadyExists
                    | std::io::ErrorKind::NotADirectory
                    | std::io::ErrorKind::IsADirectory
            ) =>
        {
            false
        }
        Err(error) => panic!("unexpected oracle error: {error}"),
    }
}

#[test]
fn export_preserves_source_location() {
    let ordinary: &[(&str, &str)] = &[];
    for (dir, links) in [
        ("Sessions", ordinary),
        ("Sessions/nested", &[]),
        ("Sessions/nested/deeper", &[]),
        #[cfg(unix)]
        ("via/../Sessions", &[]),
        #[cfg(unix)]
        ("via/link", &[("via/link", "../real")]),
        #[cfg(unix)]
        (
            "via/link",
            &[("via/link", "../hop/next"), ("hop/next", "../real")],
        ),
        #[cfg(unix)]
        (
            "via/link",
            &[
                ("via/link", "../hop/next/.."),
                ("hop/next", "../step/last"),
                ("step/last", "../real"),
            ],
        ),
    ] {
        let dir = Path::new(dir);
        let resolved = dir.strip_prefix("via/..").unwrap_or(dir);
        let source = resolved.join("2026-01-02T03-04-05-678Z_reserved.jsonl");
        let alternate = source.with_extension("JSONL");
        let outputs = [
            source.clone(),
            alternate.clone(),
            #[cfg(windows)]
            source.with_extension("jsonl."),
            #[cfg(windows)]
            source.with_extension("jsonl "),
            alternate.join("export.jsonl"),
            source.join("export.jsonl"),
            resolved.to_owned(),
            "via".into(),
            "via/branch.jsonl".into(),
            "hop".into(),
            "hop/branch.jsonl".into(),
            "step".into(),
            "real".into(),
            source.file_name().unwrap().into(),
            "sessions".into(),
            resolved.join("sibling.jsonl"),
            source.with_extension("jsonl-more").join("export.jsonl"),
            "Sessions-more".into(),
        ];
        let stored = dir.join(source.file_name().unwrap());
        for output in outputs {
            let distinct = can_coexist(&stored, &output, links);
            for flushed in [false, true] {
                let temp = tempfile::tempdir().unwrap();
                let root = temp.path();
                #[cfg(unix)]
                install_links(root, links);
                let store = SessionStore::new(root.join("agent"), ExportSources::new());
                let mut options = CreateOptions::default();
                options.session_dir = Some(root.join(dir));
                options.id = Some("reserved".to_owned());
                let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
                let file = root.join(&stored);
                assert_eq!(manager.session_file(), Some(file.as_path()));
                if flushed {
                    manager.append(NewEntry::Message(user("before"))).unwrap();
                }
                let before = manager.session().to_jsonl().unwrap();
                let result = manager.export_jsonl(root, root, Some(&output), |_, _| Vec::new());
                if distinct {
                    let path = result.unwrap();
                    assert_eq!(path, root.join(&output));
                    assert_eq!(fs::read_to_string(&path).unwrap(), before);
                    if !flushed && links.is_empty() && path.parent() == Some(root) {
                        assert_eq!(fs::read_dir(root).unwrap().count(), 1, "{output:?}");
                    }
                } else {
                    assert!(
                        matches!(result, Err(BranchExportError::SourceConflict { .. })),
                        "{dir:?}, {links:?}, {output:?}, flushed={flushed}: {result:?}"
                    );
                    if flushed {
                        assert_eq!(fs::read_to_string(&file).unwrap(), before);
                    } else if !links.is_empty() {
                        assert_eq!(fs::read_dir(root).unwrap().count(), links.len() + 1);
                        for (name, target) in links {
                            let link = root.join(name);
                            assert_eq!(fs::read_dir(link.parent().unwrap()).unwrap().count(), 1);
                            assert_eq!(fs::read_link(link).unwrap(), Path::new(target));
                        }
                        assert!(fs::read_dir(root.join("real")).unwrap().next().is_none());
                    } else {
                        assert!(fs::read_dir(root).unwrap().next().is_none(), "{output:?}");
                    }
                }
                manager.append(NewEntry::Message(user("after"))).unwrap();
                let reopened = store.open(&file, OpenOptions::default()).unwrap();
                let history = reopened.session().to_jsonl().unwrap();
                assert_eq!(history, manager.session().to_jsonl().unwrap());
                assert!(history.starts_with(&before));
                assert_eq!(history.lines().count(), before.lines().count() + 1);
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn export_rejects_unresolvable_source_links() {
    for target in ["../missing", "../via/link"] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        install_links(root, &[("via/link", "../hop/next"), ("hop/next", target)]);
        let store = SessionStore::new(root, ExportSources::new());
        let mut options = CreateOptions::default();
        options.session_dir = Some(root.join("via/link"));
        let manager = store.create("/project", options).unwrap();
        let output = root.join("new/branch.jsonl");
        assert!(matches!(
            manager.export_jsonl(root, root, Some(&output), |_, _| Vec::new()),
            Err(BranchExportError::Io { .. })
        ));
        assert!(!root.join("new").try_exists().unwrap());
    }
}

#[cfg(unix)]
#[test]
fn export_checks_native_source_lookup() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    fs::write(root.join("ordinary"), "file").unwrap();
    fs::create_dir(root.join("real")).unwrap();
    let restricted = root.join("unsearchable");
    fs::create_dir(&restricted).unwrap();
    let mut dirs = vec![
        root.join("ordinary/../real"),
        root.join("missing/../ordinary/../real"),
    ];
    fs::set_permissions(&restricted, fs::Permissions::from_mode(0o600)).unwrap();
    if let Err(error) = fs::metadata(restricted.join("../real")) {
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        dirs.push(restricted.join("../real"));
        dirs.push(root.join("missing/../unsearchable/../real"));
    }
    for dir in dirs {
        let mut options = CreateOptions::default();
        options.session_dir = Some(dir);
        let manager = store.create("/project", options).unwrap();
        let file = manager.session_file().unwrap();
        let native = if let Ok(rest) = file.strip_prefix(root.join("missing/..")) {
            fs::metadata(root.join(rest)).unwrap_err()
        } else {
            fs::metadata(file).unwrap_err()
        };
        assert_ne!(native.kind(), std::io::ErrorKind::NotFound);
        let previous = root.join("previous");
        fs::write(&previous, "previous").unwrap();
        for output in [&previous, &root.join("new/export.jsonl")] {
            let result = manager.export_jsonl(root, root, Some(output), |_, _| Vec::new());
            assert!(
                matches!(result, Err(BranchExportError::Io { ref source, .. }) if source.kind() == native.kind()),
                "{file:?}: expected {native:?}, got {result:?}"
            );
            assert_eq!(fs::read(&previous).unwrap(), b"previous");
            assert!(!root.join("new").try_exists().unwrap());
            assert!(!root.join("missing").try_exists().unwrap());
        }
    }
    fs::set_permissions(&restricted, fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn export_missing_flushed_source_does_not_block_recovery() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let mut manager = store
        .create(root.to_str().unwrap(), CreateOptions::default())
        .unwrap();
    manager.append(NewEntry::Message(user("before"))).unwrap();
    let file = manager.session_file().unwrap().to_owned();
    let backup = root.join("backup");
    fs::rename(&file, &backup).unwrap();
    let output = file.join("nested/export.jsonl");
    let result = manager.export_jsonl(root, root, Some(&output), |_, _| Vec::new());
    assert!(!file.try_exists().unwrap());
    assert!(
        matches!(result, Err(BranchExportError::Io { ref source, .. }) if source.kind() == std::io::ErrorKind::NotFound),
        "{result:?}"
    );
    fs::rename(backup, &file).unwrap();
    manager.append(NewEntry::Message(user("after"))).unwrap();
    let reopened = store.open(&file, OpenOptions::default()).unwrap();
    assert_eq!(
        reopened.session().to_jsonl().unwrap(),
        manager.session().to_jsonl().unwrap()
    );
}

#[cfg(unix)]
#[test]
fn export_exact_reservation_needs_no_write_access() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    fs::create_dir(root.join("via")).unwrap();
    for (id, dir) in [("direct", root.to_owned()), ("parent", root.join("via/.."))] {
        let mut options = CreateOptions::default();
        options.session_dir = Some(dir);
        options.id = Some(id.to_owned());
        let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
        let file = root.join(manager.session_file().unwrap().file_name().unwrap());
        fs::set_permissions(root, fs::Permissions::from_mode(0o500)).unwrap();
        let result = manager.export_jsonl(root, root, Some(&file), |_, _| Vec::new());
        fs::set_permissions(root, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            matches!(result, Err(BranchExportError::SourceConflict { .. })),
            "{id}: {result:?}"
        );
        assert!(!file.try_exists().unwrap());
        manager.append(NewEntry::Message(user("after"))).unwrap();
        let reopened = store.open(&file, OpenOptions::default()).unwrap();
        assert_eq!(
            reopened.session().to_jsonl().unwrap(),
            manager.session().to_jsonl().unwrap()
        );
    }
}

#[test]
fn export_literal_siblings_of_unwritten_source() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let mut options = CreateOptions::default();
    options.session_dir = Some(root.to_owned());
    let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
    let file = manager.session_file().unwrap().to_owned();
    // On Windows the stored path is ordinary, but these outputs use the
    // canonical verbatim namespace, where the last dot or space is literal.
    let directory = fs::canonicalize(root).unwrap();
    for suffix in [".", " "] {
        let mut name = file.file_name().unwrap().to_owned();
        name.push(suffix);
        let output = directory.join(name);
        let path = manager
            .export_jsonl(root, root, Some(&output), |_, _| Vec::new())
            .unwrap();
        assert_eq!(path, output);
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            manager.session().to_jsonl().unwrap()
        );
        assert!(!file.try_exists().unwrap());
    }
    manager.append(NewEntry::Message(user("after"))).unwrap();
    let reopened = store.open(&file, OpenOptions::default()).unwrap();
    assert_eq!(
        reopened.session().to_jsonl().unwrap(),
        manager.session().to_jsonl().unwrap()
    );
}

#[cfg(unix)]
#[test]
fn export_requires_readable_flushed_source() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let mut manager = store
        .create(root.to_str().unwrap(), CreateOptions::default())
        .unwrap();
    manager.append(NewEntry::Message(user("before"))).unwrap();
    let file = manager.session_file().unwrap();
    let previous = root.join("previous");
    fs::write(&previous, "previous").unwrap();
    let check = |native: std::io::Error| {
        for output in [&previous, &root.join("new/export.jsonl")] {
            let result = manager.export_jsonl(root, root, Some(output), |_, _| Vec::new());
            assert!(
                matches!(result, Err(BranchExportError::Io { ref source, .. }) if source.kind() == native.kind()),
                "{result:?}"
            );
            assert_eq!(fs::read(&previous).unwrap(), b"previous");
            assert!(!root.join("new").try_exists().unwrap());
        }
    };
    fs::set_permissions(file, fs::Permissions::from_mode(0o000)).unwrap();
    if let Err(error) = fs::File::open(file) {
        check(error);
    }
    fs::remove_file(file).unwrap();
    check(fs::File::open(file).unwrap_err());
    fs::create_dir(file).unwrap();
    assert!(matches!(
        manager.export_jsonl(root, root, Some(&previous), |_, _| Vec::new()),
        Err(BranchExportError::Io { .. })
    ));
    assert_eq!(fs::read(previous).unwrap(), b"previous");
}

#[cfg(target_os = "macos")]
#[test]
fn export_preserves_directory_identity() {
    use std::os::unix::fs::MetadataExt;

    let temp = tempfile::tempdir_in("/private/tmp").unwrap();
    let root = temp.path();
    let alternate = Path::new("/System/Volumes/Data").join(root.strip_prefix("/").unwrap());
    let store = SessionStore::new(root, ExportSources::new());
    for flushed in [false, true] {
        let dir = root.join(flushed.to_string());
        fs::create_dir(&dir).unwrap();
        let output = alternate.join(flushed.to_string());
        let left = fs::metadata(&dir).unwrap();
        let right = fs::metadata(&output).unwrap();
        assert_eq!((left.dev(), left.ino()), (right.dev(), right.ino()));
        let mut options = CreateOptions::default();
        options.session_dir = Some(dir);
        let mut manager = store.create("/project", options).unwrap();
        if flushed {
            manager.append(NewEntry::Message(user("before"))).unwrap();
        }
        assert!(matches!(
            manager.export_jsonl(root, root, Some(&output), |_, _| Vec::new()),
            Err(BranchExportError::SourceConflict { .. })
        ));
        let alias = output.join(manager.session_file().unwrap().file_name().unwrap());
        let result = manager.export_jsonl(root, root, Some(&alias), |_, _| Vec::new());
        assert!(
            matches!(result, Err(BranchExportError::SourceConflict { .. })),
            "{result:?}"
        );
        manager.append(NewEntry::Message(user("after"))).unwrap();
        let reopened = store
            .open(manager.session_file().unwrap(), OpenOptions::default())
            .unwrap();
        assert_eq!(
            reopened.session().to_jsonl().unwrap(),
            manager.session().to_jsonl().unwrap()
        );
    }
}

fn concurrent_siblings(root: &Path, first: &SessionManager, second: &SessionManager) {
    for trial in 0..10 {
        let parent = root.join(trial.to_string()).join("d/".repeat(30));
        let barrier = std::sync::Barrier::new(2);
        let export = |manager: &SessionManager, name: &str| {
            let path = parent.join(name);
            let result = manager.export_jsonl(root, root, Some(&path), |parent, stamp| {
                barrier.wait();
                vec![trailing_entry(name, parent, stamp)]
            });
            assert_eq!(result.unwrap(), path);
            assert_eq!(records(&fs::read_to_string(path).unwrap())[1]["id"], name);
        };
        std::thread::scope(|scope| {
            scope.spawn(|| export(first, "a.jsonl"));
            export(second, "b.jsonl");
        });
        assert_eq!(fs::read_dir(parent).unwrap().count(), 2);
    }
}

#[test]
fn export_concurrent_memory_siblings() {
    let temp = tempfile::tempdir().unwrap();
    let session = Session::new(
        temp.path().to_str().unwrap(),
        NewSessionOptions::default(),
        ExportSources::new(),
    )
    .unwrap();
    let manager = SessionManager::in_memory(session);
    concurrent_siblings(temp.path(), &manager, &manager);
    assert_eq!(manager.session().cwd(), temp.path().to_str().unwrap());
    race_reservation(Some(&manager), 32);
}

#[test]
fn export_concurrent_independent_siblings() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    let create = |id: &str| {
        let mut options = CreateOptions::default();
        options.session_dir = Some(root.join("sessions"));
        options.id = Some(id.to_owned());
        store.create(root.to_str().unwrap(), options).unwrap()
    };
    let second = create("second");
    concurrent_siblings(root, &create("first"), &second);
    race_reservation(Some(&second), 32);
}

#[cfg(unix)]
#[test]
fn export_refuses_non_regular_destination() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let session = Session::new(
        "/project",
        NewSessionOptions::default(),
        ExportSources::new(),
    )
    .unwrap();
    let manager = SessionManager::in_memory(session);
    let link = root.join("output");
    let target = root.join("target");
    fs::write(&target, b"previous").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let result = manager.export_jsonl(root, root, Some(&link), |_, _| Vec::new());
    assert!(
        matches!(result, Err(BranchExportError::Io { .. })),
        "{result:?}"
    );
    assert_eq!(fs::read_link(link).unwrap(), target);
    assert_eq!(fs::read(target).unwrap(), b"previous");
}

#[test]
fn export_concurrent_sibling_preserves_reservation() {
    race_reservation(None, 128);
}

fn race_reservation(peer: Option<&SessionManager>, trials: usize) {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    #[cfg(unix)]
    std::os::unix::fs::symlink(".", root.join("link")).unwrap();
    let insensitive = root.join("CASE");
    fs::File::create_new(&insensitive).unwrap();
    let case_alias = root.join("case").try_exists().unwrap();
    for i in 0..trials {
        let dir = root.join(i.to_string());
        let mut options = CreateOptions::default();
        options.session_dir = Some(if cfg!(unix) {
            root.join("link").join(i.to_string())
        } else {
            dir.clone()
        });
        let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
        let file = manager.session_file().unwrap().to_owned();
        let sibling = dir.join("copy.jsonl");
        #[cfg(unix)]
        let alias = root
            .join("link/".repeat(i % 16))
            .join(file.strip_prefix(root).unwrap());
        #[cfg(not(unix))]
        let alias = file.clone();
        let reserved = match i % 3 {
            0 => file.clone(),
            1 if case_alias => alias.with_extension("JSONL"),
            _ => alias,
        };
        let barrier = std::sync::Barrier::new(2);
        let export = |manager: &SessionManager, path: &Path| {
            manager.export_jsonl(root, root, Some(path), |_, _| {
                barrier.wait();
                Vec::new()
            })
        };
        let sender = peer.unwrap_or(&manager);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| export(sender, &sibling));
            let result = export(&manager, &reserved);
            assert_eq!(other.join().unwrap().unwrap(), sibling);
            assert_eq!(
                fs::read_to_string(&sibling).unwrap(),
                sender.session().to_jsonl().unwrap()
            );
            assert!(
                matches!(result, Err(BranchExportError::SourceConflict { .. })),
                "{i}: {result:?}"
            );
        });
        assert!(!file.try_exists().unwrap());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        manager.append(NewEntry::Message(user("after"))).unwrap();
        let reopened = store.open(&file, OpenOptions::default()).unwrap();
        assert_eq!(
            reopened.session().to_jsonl().unwrap(),
            manager.session().to_jsonl().unwrap()
        );
    }
}

#[test]
fn export_during_recursive_sibling_creation() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    #[cfg(unix)]
    std::os::unix::fs::symlink(".", root.join("link")).unwrap();
    for i in 0..4 {
        let first = root.join(i.to_string());
        let dir = first.join("d/".repeat(90));
        let mut options = CreateOptions::default();
        options.session_dir = Some(dir.clone());
        let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
        let file = manager.session_file().unwrap().to_owned();
        let sibling = dir.join("copy.jsonl");
        let reserved = if cfg!(unix) && i % 2 == 1 {
            root.join("link").join(file.strip_prefix(root).unwrap())
        } else {
            file.clone()
        };
        std::thread::scope(|scope| {
            let other =
                scope.spawn(|| manager.export_jsonl(root, root, Some(&sibling), |_, _| Vec::new()));
            while !first.try_exists().unwrap() && !other.is_finished() {
                std::thread::yield_now();
            }
            let result = manager.export_jsonl(root, root, Some(&reserved), |_, _| Vec::new());
            assert_eq!(other.join().unwrap().unwrap(), sibling);
            assert!(
                matches!(result, Err(BranchExportError::SourceConflict { .. })),
                "{i}: {result:?}"
            );
        });
        assert!(!file.try_exists().unwrap());
        manager.append(NewEntry::Message(user("after"))).unwrap();
        let reopened = store.open(&file, OpenOptions::default()).unwrap();
        assert_eq!(
            reopened.session().to_jsonl().unwrap(),
            manager.session().to_jsonl().unwrap()
        );
    }
}

#[cfg(unix)]
#[test]
fn export_write_failure_cleans_up() {
    use std::process::Command;

    if let Some(path) = std::env::var_os("OVO_EXPORT_CHILD_OUTPUT") {
        let mut session = Session::new(
            "/project",
            NewSessionOptions::default(),
            ExportSources::new(),
        )
        .unwrap();
        append_user(&mut session, &"x".repeat(8192));
        let manager = SessionManager::in_memory(session);
        let root = std::env::current_dir().unwrap();
        let result = manager.export_jsonl(&root, &root, Some(Path::new(&path)), |_, _| Vec::new());
        assert!(
            matches!(result, Err(BranchExportError::Io { ref source, .. }) if source.kind() == std::io::ErrorKind::FileTooLarge),
            "{result:?}"
        );
        return;
    }

    // Limit just the child and turn SIGXFSZ into a normal write error.
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("previous.jsonl");
    fs::write(&output, b"previous").unwrap();
    let child = Command::new("/bin/sh")
        .args(["-c", r#"trap '' XFSZ; ulimit -f 1 && exec "$@""#, "sh"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "export::export_write_failure_cleans_up"])
        .env("OVO_EXPORT_CHILD_OUTPUT", &output)
        .output()
        .unwrap();
    assert!(child.status.success(), "{child:?}");
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
}

#[cfg(windows)]
#[test]
fn export_through_junction_preserves_source() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = SessionStore::new(root, ExportSources::new());
    fs::create_dir(root.join("real")).unwrap();
    fs::create_dir(root.join("via")).unwrap();
    assert!(
        std::process::Command::new("cmd.exe")
            .current_dir(root)
            .args(["/d", "/c", "mklink", "/J", r"via\link", "real"])
            .status()
            .unwrap()
            .success()
    );
    for flushed in [false, true] {
        let mut options = CreateOptions::default();
        let dir = root.join("via/link");
        options.session_dir = Some(dir.clone());
        options.id = Some(flushed.to_string());
        let mut manager = store.create(root.to_str().unwrap(), options).unwrap();
        if flushed {
            manager.append(NewEntry::Message(user("before"))).unwrap();
        }
        let output = dir.join("copy.jsonl");
        let published = manager
            .export_jsonl(root, root, Some(&output), |_, _| Vec::new())
            .unwrap();
        assert_eq!(published, output);
        let real = root.join("real/copy.jsonl");
        clack_private_fs::require_private_file(&real).unwrap();
        assert_eq!(
            fs::read_to_string(real).unwrap(),
            manager.session().to_jsonl().unwrap()
        );
        manager.append(NewEntry::Message(user("after"))).unwrap();
        let reopened = store
            .open(manager.session_file().unwrap(), OpenOptions::default())
            .unwrap();
        assert_eq!(
            reopened.session().to_jsonl().unwrap(),
            manager.session().to_jsonl().unwrap()
        );
    }
}

#[derive(Clone, Debug)]
struct GeneratedRow {
    use_parent: bool,
    choice: usize,
    text: String,
}

fn generated_rows() -> impl Strategy<Value = Vec<GeneratedRow>> {
    prop::collection::vec(
        (prop::bool::weighted(0.8), any::<usize>(), ".{0,12}").prop_map(
            |(use_parent, choice, text)| GeneratedRow {
                use_parent,
                choice,
                text,
            },
        ),
        0..12,
    )
}

fn oracle_path(rows: &[GeneratedRow]) -> Vec<String> {
    let parents: std::collections::HashMap<String, Option<String>> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let parent = if index == 0 || !row.use_parent {
                None
            } else {
                Some(format!("e{}", row.choice % index))
            };
            (format!("e{index}"), parent)
        })
        .collect();
    let mut path = Vec::new();
    let mut current = rows.last().map(|_| format!("e{}", rows.len() - 1));
    while let Some(id) = current {
        current = parents.get(&id).cloned().flatten();
        path.push(id);
    }
    path.reverse();
    path
}

fn generated_records(rows: &[GeneratedRow], cwd: &str) -> Vec<Value> {
    let mut records = vec![serde_json::json!({
        "type": "session",
        "version": 3,
        "id": "generated-export",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "cwd": cwd,
    })];
    for (index, row) in rows.iter().enumerate() {
        let parent = if index == 0 || !row.use_parent {
            None
        } else {
            Some(format!("e{}", row.choice % index))
        };
        records.push(serde_json::json!({
            "type": "custom",
            "customType": "generated",
            "id": format!("e{index}"),
            "parentId": parent,
            "timestamp": "2026-01-01T00:00:01.000Z",
            "data": {
                "text": row.text,
            },
        }));
    }
    records
}

proptest! {
    #[test]
    fn generated_branch_round_trips(rows in generated_rows()) {
        let path = oracle_path(&rows);
        let cwd = if cfg!(windows) { r"C:\project" } else { "/project" };
        let input_records = generated_records(&rows, cwd);
        let session = Session::from_records(
            cwd,
            NewSessionOptions::default(),
            input_records,
            ExportSources::new(),
        )
        .expect("generated session");
        let before = session.to_jsonl().expect("generated source");
        let exported = session
            .serialize_branch(|_parent, _timestamp| Vec::new())
            .expect("serialize generated branch");

        prop_assert!(exported.ends_with('\n'));
        prop_assert!(!exported.ends_with("\n\n"));
        let output_records = records(&exported);
        prop_assert_eq!(output_records.len(), path.len() + 1);
        for (index, id) in path.iter().enumerate() {
            let record = &output_records[index + 1];
            prop_assert_eq!(&record["id"], id);
            if index == 0 {
                prop_assert_eq!(&record["parentId"], &Value::Null);
            } else {
                prop_assert_eq!(&record["parentId"], &Value::String(path[index - 1].clone()));
            }
        }
        prop_assert_eq!(
            session.to_jsonl().expect("generated source after"),
            before
        );

        let reparsed = ovo_session::parse_session_lines(&exported);
        let reopened = Session::from_records(
            cwd,
            NewSessionOptions::default(),
            reparsed,
            ExportSources::new(),
        )
        .expect("reopen generated export");
        let roundtrip_ids: Vec<String> = reopened
            .branch_path(None)
            .iter()
            .filter_map(|entry| entry.id().map(str::to_owned))
            .collect();
        prop_assert_eq!(roundtrip_ids, path);
    }
}
