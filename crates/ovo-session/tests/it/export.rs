//! `SESSION-EXPORT`: active-branch JSONL export, trailing-entry validation,
//! atomic publication and frozen upstream vectors.

#![cfg(unix)]
// parity: SESSION-EXPORT

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use ovo_agent::AgentMessage;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::UserMessage;
use ovo_session::{BranchExportError, Entry, NewEntry, NewSessionOptions, Session, Sources};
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

#[test]
fn branch_export_round_trips() {
    let sources = ExportSources::new();
    let mut session = Session::new(
        "/project",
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
    assert_eq!(exported_records[0]["cwd"], "/project");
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
            vec![trailing_entry("tail-1", parent, timestamp)]
        })
        .expect("serialize with trailing entry");
    let tailed_records = records(&with_tail);
    assert_eq!(tailed_records.len(), 4);
    assert_eq!(tailed_records[3]["id"], "tail-1");
    assert_eq!(tailed_records[3]["parentId"], fork);
    assert_eq!(session.to_jsonl().expect("source jsonl after tail"), before);

    let invalid_parent = session
        .serialize_branch(|_parent, timestamp| {
            vec![trailing_entry("bad-parent", Some("missing"), timestamp)]
        })
        .expect_err("wrong trailing parent is rejected");
    assert!(matches!(
        invalid_parent,
        BranchExportError::InvalidEntry { .. }
    ));
    assert_eq!(
        session
            .to_jsonl()
            .expect("source jsonl after invalid parent"),
        before
    );

    let duplicate = session
        .serialize_branch(move |_parent, timestamp| vec![trailing_entry(&root_id, None, timestamp)])
        .expect_err("duplicate trailing id is rejected");
    assert!(matches!(duplicate, BranchExportError::InvalidEntry { .. }));
    assert_eq!(
        session.to_jsonl().expect("source jsonl after duplicate"),
        before
    );

    let empty = Session::new(
        "/project",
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
}
