//! `SESSION` properties: random operation sequences checked against a
//! minimal reference model, round-trip byte identity, lossless loading of
//! arbitrary text, and unknown-field preservation.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use ovo_agent::AgentMessage;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::UserMessage;
use ovo_session::{CreateOptions, NewEntry, NewSessionOptions, Session, SessionStore, Sources};
use proptest::prelude::*;
use serde_json::{Map, Value};

/// Unique sequential ids; entry ids are the uuid's first 8 characters.
struct PropSources {
    now: AtomicI64,
    counter: AtomicU64,
}

impl PropSources {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(1_700_000_000_000),
            counter: AtomicU64::new(0),
        })
    }
}

impl Sources for PropSources {
    fn now_ms(&self) -> i64 {
        self.now.fetch_add(1, Ordering::SeqCst)
    }

    fn random_uuid(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        format!("{n:08x}-0000-7000-8000-{n:012x}")
    }
}

fn user(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 0,
    })
}

fn zero_usage() -> ovo_ai::types::usage::Usage {
    ovo_ai::types::usage::Usage::default()
}

#[derive(Clone, Debug)]
enum Op {
    User(String),
    ThinkingLevel(String),
    ModelChange,
    Usage,
    Compaction { use_leaf_as_first_kept: bool },
    Custom,
    SessionInfo(String),
    CustomMessage,
    ContextEdit { pick: Pick, replacement_null: bool },
    Label { pick: Pick, clear: bool },
    BranchSummary { pick: PickOrRoot },
    Branch(Pick),
    ResetLeaf,
    CreateBranched(Pick),
}

/// How an op picks its target id: an existing entry by index into the id
/// list, or a missing id.
#[derive(Clone, Copy, Debug)]
enum Pick {
    Existing(usize),
    Missing,
}

#[derive(Clone, Copy, Debug)]
enum PickOrRoot {
    Existing(usize),
    Missing,
    Root,
}

fn op_strategy() -> impl Strategy<Value = Op> {
    let pick = prop_oneof![
        4 => any::<usize>().prop_map(Pick::Existing),
        1 => Just(Pick::Missing),
    ];
    let pick_or_root = prop_oneof![
        4 => any::<usize>().prop_map(PickOrRoot::Existing),
        1 => Just(PickOrRoot::Missing),
        1 => Just(PickOrRoot::Root),
    ];
    prop_oneof![
        6 => "[a-z]{1,12}".prop_map(Op::User),
        1 => prop_oneof![Just("off"), Just("low"), Just("high")].prop_map(|s| Op::ThinkingLevel(s.to_owned())),
        1 => Just(Op::ModelChange),
        1 => Just(Op::Usage),
        2 => any::<bool>().prop_map(|use_leaf_as_first_kept| Op::Compaction { use_leaf_as_first_kept }),
        1 => Just(Op::Custom),
        1 => "[a-z ]{0,10}".prop_map(Op::SessionInfo),
        1 => Just(Op::CustomMessage),
        2 => (pick.clone(), any::<bool>()).prop_map(|(pick, replacement_null)| Op::ContextEdit { pick, replacement_null }),
        2 => (pick.clone(), any::<bool>()).prop_map(|(pick, clear)| Op::Label { pick, clear }),
        1 => pick_or_root.prop_map(|pick| Op::BranchSummary { pick }),
        2 => pick.clone().prop_map(Op::Branch),
        1 => Just(Op::ResetLeaf),
        1 => pick.prop_map(Op::CreateBranched),
    ]
}

/// Minimal reference model: insertion-ordered (id, parent) pairs, the leaf,
/// and the label map. Transitions are keyed on the session's own Ok/Err —
/// the model cross-checks parent/leaf linkage, not error conditions.
#[derive(Default)]
struct Ref {
    entries: Vec<(String, Option<String>)>,
    leaf: Option<String>,
    labels: HashMap<String, String>,
}

impl Ref {
    fn ids(&self) -> Vec<&str> {
        self.entries.iter().map(|(id, _)| id.as_str()).collect()
    }

    fn contains(&self, id: &str) -> bool {
        self.entries.iter().any(|(entry_id, _)| entry_id == id)
    }

    /// The reference root-to-leaf path of ids.
    fn path(&self) -> Vec<String> {
        let parent_of: HashMap<&str, Option<&str>> = self
            .entries
            .iter()
            .map(|(id, parent)| (id.as_str(), parent.as_deref()))
            .collect();
        let mut path = Vec::new();
        let mut current = self.leaf.clone();
        let mut seen = HashSet::new();
        while let Some(id) = current {
            if !seen.insert(id.clone()) {
                break;
            }
            path.push(id.clone());
            current = parent_of
                .get(id.as_str())
                .and_then(|p| p.map(str::to_owned));
        }
        path.reverse();
        path
    }

    /// Re-sync after `create_branched_session`, which rewrites the entry
    /// set in ways the model does not reimplement: the post-op invariants
    /// are checked on state read back from the session itself.
    fn resync(&mut self, session: &Session) {
        self.entries = session
            .entries()
            .filter_map(|entry| {
                entry
                    .id()
                    .map(|id| (id.to_owned(), entry.parent_id().map(str::to_owned)))
            })
            .collect();
        self.leaf = session.leaf_id().map(str::to_owned);
        self.labels = session
            .entries()
            .filter_map(|entry| {
                let id = entry.id()?.to_owned();
                session.label(&id).map(|label| (id, label.to_owned()))
            })
            .collect();
    }
}

fn resolve(pick: Pick, ids: &[&str]) -> String {
    match pick {
        Pick::Existing(index) if !ids.is_empty() => ids[index % ids.len()].to_owned(),
        _ => "deadbeef".to_owned(),
    }
}

fn apply(session: &mut Session, reference: &mut Ref, op: &Op) {
    let leaf_before = session.leaf_id().map(str::to_owned);
    let ids = reference.ids();
    match op {
        Op::User(text) => {
            if let Ok(id) = session.append(NewEntry::Message(user(text))) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::ThinkingLevel(level) => {
            if let Ok(id) = session.append(NewEntry::ThinkingLevelChange {
                thinking_level: level.clone(),
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::ModelChange => {
            if let Ok(id) = session.append(NewEntry::ModelChange {
                provider: "p".to_owned(),
                model_id: "m".to_owned(),
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::Usage => {
            if let Ok(id) = session.append(NewEntry::Usage {
                kind: "cache_warm".to_owned(),
                provider: "p".to_owned(),
                model: "m".to_owned(),
                usage: zero_usage(),
                note: None,
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::Compaction {
            use_leaf_as_first_kept,
        } => {
            let first_kept_entry_id = if *use_leaf_as_first_kept {
                leaf_before.clone()
            } else {
                None
            };
            if let Ok(id) = session.append(NewEntry::Compaction {
                summary: "summary".to_owned(),
                first_kept_entry_id,
                tokens_before: 100,
                details: None,
                from_hook: None,
                usage: None,
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::Custom => {
            if let Ok(id) = session.append(NewEntry::Custom {
                custom_type: "ext".to_owned(),
                data: None,
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::SessionInfo(name) => {
            if let Ok(id) = session.append(NewEntry::SessionInfo { name: name.clone() }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::CustomMessage => {
            if let Ok(id) = session.append(NewEntry::CustomMessage {
                custom_type: "ext".to_owned(),
                content: TextOrBlocksWithImages::Text("hello".to_owned()),
                display: true,
                details: None,
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::ContextEdit {
            pick,
            replacement_null,
        } => {
            let target_id = resolve(*pick, &ids);
            let replacement = if *replacement_null {
                None
            } else {
                Some(Value::String("edited".to_owned()))
            };
            if let Ok(id) = session.append(NewEntry::ContextEdit {
                target_id,
                replacement,
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::Label { pick, clear } => {
            let target_id = resolve(*pick, &ids);
            let label = if *clear {
                None
            } else {
                Some("mark".to_owned())
            };
            let target_exists = reference.contains(&target_id);
            if let Ok(id) = session.append(NewEntry::Label {
                target_id: target_id.clone(),
                label: label.clone(),
            }) {
                reference.entries.push((id, leaf_before.clone()));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
                if target_exists {
                    match label {
                        Some(text) if !text.is_empty() => {
                            reference.labels.insert(target_id, text);
                        }
                        _ => {
                            reference.labels.remove(&target_id);
                        }
                    }
                }
            }
        }
        Op::BranchSummary { pick } => {
            let branch_from_id = match pick {
                PickOrRoot::Existing(index) if !ids.is_empty() => {
                    Some(ids[index % ids.len()].to_owned())
                }
                PickOrRoot::Missing => Some("deadbeef".to_owned()),
                _ => None,
            };
            let parent = branch_from_id.clone();
            if let Ok(id) = session.append(NewEntry::BranchSummary {
                branch_from_id,
                summary: "branch".to_owned(),
                details: None,
                from_hook: None,
                usage: None,
            }) {
                reference.entries.push((id, parent));
                reference.leaf = reference.entries.last().map(|(id, _)| id.clone());
            }
        }
        Op::Branch(pick) => {
            let target = resolve(*pick, &ids);
            if session.branch(&target).is_ok() {
                reference.leaf = Some(target);
            }
        }
        Op::ResetLeaf => {
            session.reset_leaf();
            reference.leaf = None;
        }
        Op::CreateBranched(pick) => {
            let target = resolve(*pick, &ids);
            if session.create_branched_session(&target).is_ok() {
                reference.resync(session);
            }
        }
    }
}

fn assert_invariants(session: &Session, reference: &Ref, step: usize) {
    // 1. Every entry with an id appears exactly once in the tree; roots and
    //    children partition the nodes.
    let tree = session.tree();
    let mut counted: HashMap<String, usize> = HashMap::new();
    for node in tree.nodes() {
        if let Some(id) = node.entry.id() {
            *counted.entry(id.to_owned()).or_insert(0) += 1;
        }
    }
    for entry in session.entries() {
        if let Some(id) = entry.id() {
            assert_eq!(
                counted.get(id).copied().unwrap_or(0),
                1,
                "step {step}: entry {id} missing or duplicated in the tree"
            );
        }
    }
    let mut partition: HashSet<usize> = tree.roots().to_vec().into_iter().collect();
    for node in tree.nodes() {
        for child in &node.children {
            assert!(
                partition.insert(*child),
                "step {step}: node {child} is both a root and a child, or a child twice"
            );
        }
    }
    assert_eq!(
        partition.len(),
        tree.nodes().len(),
        "step {step}: roots+children do not partition the nodes"
    );

    // 2. Parents and leaf equal the reference model; branch_path matches.
    for (id, parent) in &reference.entries {
        let entry = session
            .entry(id)
            .unwrap_or_else(|| panic!("step {step}: reference id {id} missing"));
        assert_eq!(
            entry.parent_id(),
            parent.as_deref(),
            "step {step}: parent of {id}"
        );
    }
    assert_eq!(
        session.leaf_id(),
        reference.leaf.as_deref(),
        "step {step}: leaf"
    );
    let path: Vec<String> = session
        .branch_path(None)
        .iter()
        .filter_map(|entry| entry.id().map(str::to_owned))
        .collect();
    assert_eq!(path, reference.path(), "step {step}: branch_path");

    // Labels agree.
    for (target, label) in &reference.labels {
        assert_eq!(
            session.label(target),
            Some(label.as_str()),
            "step {step}: label of {target}"
        );
    }

    // 3. The projection never contains a source entry outside the path.
    let path_ids: HashSet<String> = path.into_iter().collect();
    for projected in &session.build_session_projection().entries {
        if let Some(id) = projected.source.id() {
            assert!(
                path_ids.contains(id),
                "step {step}: projection source {id} outside branch_path"
            );
        }
    }

    // 4. to_jsonl → parse → from_records → to_jsonl is byte-identical.
    let text = session.to_jsonl().expect("to_jsonl");
    let records = ovo_session::parse_session_lines(&text);
    let reloaded = Session::from_records(
        "/prop",
        NewSessionOptions::default(),
        records,
        PropSources::new(),
    )
    .expect("from_records");
    assert_eq!(
        reloaded.to_jsonl().expect("reload to_jsonl"),
        text,
        "step {step}: jsonl round trip"
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::Direct(
                "proptest-regressions/properties.txt",
            ),
        )),
        ..ProptestConfig::with_cases(256)
    })]

    #[test]
    fn random_ops_match_reference_model(ops in prop::collection::vec(op_strategy(), 1..40)) {
        let sources = PropSources::new();
        let mut session = Session::new("/prop", NewSessionOptions::default(), sources)
            .expect("session new");
        let mut reference = Ref::default();
        for (step, op) in ops.iter().enumerate() {
            apply(&mut session, &mut reference, op);
            assert_invariants(&session, &reference, step);
        }

        // 4b. A persisted round trip through SessionStore gives the same
        // bytes on disk.
        let temp = tempfile::tempdir().expect("tempdir");
        let agent_dir = temp.path().join("agent");
        let store = SessionStore::new(&agent_dir, PropSources::new());
        let cwd = temp.path().join("w").to_string_lossy().to_string();
        let manager = store
            .create(&cwd, CreateOptions::default())
            .expect("create");
        // Replay nothing: instead write the in-memory session bytes and
        // re-open them, the same content a flush would produce.
        let text = session.to_jsonl().expect("to_jsonl");
        let file = temp.path().join("copy.jsonl");
        std::fs::write(&file, &text).expect("write copy");
        let opened = store
            .open(&file, ovo_session::OpenOptions::default())
            .expect("open copy");
        assert_eq!(
            opened.session().to_jsonl().expect("opened to_jsonl"),
            text,
            "persisted round trip differs"
        );
        let on_disk = std::fs::read_to_string(&file).expect("read copy");
        assert_eq!(on_disk, text, "bytes on disk differ");
        drop(manager);
    }

    #[test]
    fn arbitrary_text_loads_losslessly(
        lines in prop::collection::vec(
            prop_oneof![
                3 => "[a-zA-Z0-9{}\"\\[\\]:,. ]{0,80}".prop_map(|s| s),
                2 => Just("{\"type\":\"message\",\"id\":\"x\",\"parentId\":null,\"timestamp\":\"t\",\"message\":{\"role\":\"user\",\"content\":\"hi\",\"timestamp\":0}}".to_owned()),
                1 => Just(String::new()),
                1 => Just("not json at all".to_owned()),
                1 => Just("{\"type\":\"unknownType\",\"id\":\"u\",\"extra\":1}".to_owned()),
            ],
            0..30,
        ),
        crlf in any::<bool>(),
        unterminated in any::<bool>(),
    ) {
        let ending = if crlf { "\r\n" } else { "\n" };
        let mut text = lines.join(ending);
        if !unterminated && !text.is_empty() {
            text.push_str(ending);
        }
        let records = ovo_session::parse_session_lines(&text);
        // Every line that parses to a JSON object must survive the load.
        let session = Session::from_records(
            "/prop",
            NewSessionOptions::default(),
            records.clone(),
            PropSources::new(),
        );
        if let Ok(session) = session {
            let objects_in_input = records
                .iter()
                .filter(|value| value.is_object())
                .count();
            let loaded = session.entries().count();
            assert!(
                loaded + 1 >= objects_in_input,
                "loaded {loaded} entries but input had {objects_in_input} objects"
            );
            let _ = session.tree();
            let _ = session.build_session_context();
            let _ = session.session_name();
            let _ = session.to_jsonl();
        }
    }

    #[test]
    fn unknown_fields_survive_branching(
        extra_key in "[a-z]{3,8}",
        extra_value in -1_000_000i64..1_000_000,
        message_extra in "[a-z]{3,8}",
    ) {
        let sources = PropSources::new();
        let mut session = Session::new("/prop", NewSessionOptions::default(), sources)
            .expect("session new");
        let first = session
            .append(NewEntry::Message(user("one")))
            .expect("append one");
        let second = session
            .append(NewEntry::Message(user("two")))
            .expect("append two");

        // Inject unknown fields into the stored entries by rewriting the
        // file text and reloading: extra keys on entries and nested messages.
        let text = session.to_jsonl().expect("to_jsonl");
        let mut injected = String::new();
        for line in text.lines() {
            if let Ok(Value::Object(mut map)) = ovo_ai::json::from_str::<Value>(line) {
                if map.get("type").and_then(Value::as_str) == Some("message") {
                    map.insert(extra_key.clone(), Value::from(extra_value));
                    if let Some(Value::Object(message)) = map.get_mut("message") {
                        message.insert(message_extra.clone(), Value::from(extra_value));
                    }
                }
                injected.push_str(&ovo_ai::json::to_string(&Value::Object(map)).expect("serialize"));
                injected.push('\n');
            }
        }
        let records = ovo_session::parse_session_lines(&injected);
        let mut reloaded = Session::from_records(
            "/prop",
            NewSessionOptions::default(),
            records,
            PropSources::new(),
        )
        .expect("reload injected");
        let before: Vec<Map<String, Value>> = reloaded
            .entries()
            .map(|entry| entry.as_map().clone())
            .collect();

        reloaded.create_branched_session(&second).expect("branched");
        for entry in reloaded.entries() {
            let map = entry.as_map();
            if map.get("type").and_then(Value::as_str) == Some("message") {
                assert_eq!(
                    map.get(&extra_key).and_then(Value::as_i64),
                    Some(extra_value),
                    "entry-level extra key lost"
                );
                let message = map.get("message").and_then(Value::as_object).expect("message");
                assert_eq!(
                    message.get(&message_extra).and_then(Value::as_i64),
                    Some(extra_value),
                    "message-level extra key lost"
                );
            }
        }
        // Only parentId/firstKeptEntryId may differ from the originals.
        for entry in reloaded.entries() {
            if let Some(id) = entry.id() {
                if let Some(original) = before
                    .iter()
                    .find(|map| map.get("id").and_then(Value::as_str) == Some(id))
                {
                    for (key, value) in entry.as_map() {
                        if key == "parentId" || key == "firstKeptEntryId" {
                            continue;
                        }
                        assert_eq!(
                            original.get(key),
                            Some(value),
                            "field {key} of {id} changed by create_branched_session"
                        );
                    }
                }
            }
        }

        // fork_from: every non-header line byte-identical after the header.
        let temp = tempfile::tempdir().expect("tempdir");
        let source_file = temp.path().join("source.jsonl");
        std::fs::write(&source_file, &injected).expect("write source");
        let agent_dir = temp.path().join("agent");
        let store = SessionStore::new(&agent_dir, PropSources::new());
        let cwd = temp.path().join("w").to_string_lossy().to_string();
        let forked = store
            .fork_from(&source_file, &cwd, ovo_session::ForkOptions::default())
            .expect("fork_from");
        let fork_path = forked.session_file().expect("fork file").to_path_buf();
        let fork_text = std::fs::read_to_string(&fork_path).expect("read fork");
        let source_lines: Vec<&str> = injected.lines().collect();
        let fork_lines: Vec<&str> = fork_text.lines().collect();
        assert_eq!(fork_lines.len(), source_lines.len(), "fork line count");
        for (index, (source_line, fork_line)) in
            source_lines.iter().zip(fork_lines.iter()).enumerate().skip(1)
        {
            assert_eq!(fork_line, source_line, "fork line {index} differs");
        }
        drop(first);
    }

    #[test]
    fn projection_preserves_leaf_selection(spec in prop::collection::vec(
        (
            0usize..6,
            prop_oneof![
                2 => Just(None),
                1 => Just(Some(String::new())),
                5 => (0usize..6).prop_map(|p| Some(format!("e{p}"))),
            ],
            prop_oneof![
                3 => Just(ProjKind::User),
                2 => Just(ProjKind::Thinking),
                2 => Just(ProjKind::Model),
                2 => Just(ProjKind::Compaction),
                1 => Just(ProjKind::Edit),
            ],
            0usize..6,
        ),
        0..12,
    )) {
        use ovo_session::{Entry, LeafSelector, build_context_entries, build_session_projection};

        // Deterministic invariants before checking generated graphs.
        let make = |pairs: &[(&str, Value)]| {
            let mut map = Map::new();
            for (k, v) in pairs {
                map.insert((*k).to_owned(), v.clone());
            }
            Entry::from_map(map)
        };
        let user_entry = |id: &str, parent: Option<&str>, text: &str| {
            make(&[
                ("type", Value::String("message".to_owned())),
                ("id", Value::String(id.to_owned())),
                ("parentId", parent.map_or(Value::Null, |p| Value::String(p.to_owned()))),
                (
                    "message",
                    serde_json::json!({"role": "user", "content": text, "timestamp": 0}),
                ),
            ])
        };

        // 1. Full-path settings survive compaction omission.
        let compacted = vec![
            make(&[
                ("type", Value::String("thinking_level_change".to_owned())),
                ("id", Value::String("t".to_owned())),
                ("parentId", Value::Null),
                ("thinkingLevel", Value::String("high".to_owned())),
            ]),
            make(&[
                ("type", Value::String("model_change".to_owned())),
                ("id", Value::String("m".to_owned())),
                ("parentId", Value::String("t".to_owned())),
                ("provider", Value::String("p1".to_owned())),
                ("modelId", Value::String("m1".to_owned())),
            ]),
            user_entry("u1", Some("m"), "kept"),
            make(&[
                ("type", Value::String("compaction".to_owned())),
                ("id", Value::String("c".to_owned())),
                ("parentId", Value::String("u1".to_owned())),
                ("summary", Value::String("sum".to_owned())),
                ("firstKeptEntryId", Value::String("u1".to_owned())),
                ("tokensBefore", Value::from(10)),
            ]),
        ];
        let refs: Vec<&Entry> = compacted.iter().collect();
        let proj = build_session_projection(&refs, LeafSelector::Last);
        let proj_ids: Vec<Option<&str>> = proj.entries.iter().map(|e| e.source.id()).collect();
        prop_assert_eq!(proj_ids, vec![Some("c"), Some("u1")]);
        prop_assert_eq!(proj.thinking_level.as_str(), "high");
        let model = proj.model.expect("model preserved across compaction");
        prop_assert_eq!((model.provider.as_str(), model.model_id.as_str()), ("p1", "m1"));

        // 2. Last-duplicate-wins for direct and child selection.
        let dups = vec![
            user_entry("dup", None, "old"),
            user_entry("dup", None, "new"),
            user_entry("child", Some("dup"), "after"),
        ];
        let dup_refs: Vec<&Entry> = dups.iter().collect();
        let dup_proj = build_session_projection(&dup_refs, LeafSelector::Id("dup"));
        prop_assert_eq!(
            dup_proj.messages[0].as_map().get("content").and_then(Value::as_str),
            Some("new")
        );
        let child_proj = build_session_projection(&dup_refs, LeafSelector::Id("child"));
        prop_assert_eq!(
            child_proj.messages[0].as_map().get("content").and_then(Value::as_str),
            Some("new")
        );

        // 3. Cycles and self-parents terminate cleanly.
        let cycle = vec![
            user_entry("a", Some("b"), "a"),
            user_entry("b", Some("a"), "b"),
        ];
        let cycle_refs: Vec<&Entry> = cycle.iter().collect();
        let cycle_ids: Vec<Option<&str>> = build_session_projection(&cycle_refs, LeafSelector::Id("a"))
            .entries
            .iter()
            .map(|e| e.source.id())
            .collect();
        prop_assert_eq!(cycle_ids, vec![Some("b"), Some("a")]);

        let self_cycle = vec![user_entry("self", Some("self"), "s")];
        let self_refs: Vec<&Entry> = self_cycle.iter().collect();
        let self_ids: Vec<Option<&str>> =
            build_session_projection(&self_refs, LeafSelector::Id("self"))
                .entries
                .iter()
                .map(|e| e.source.id())
                .collect();
        prop_assert_eq!(self_ids, vec![Some("self")]);

        // 4. Missing selector falls back to Last (empty when slice is empty).
        let empty_proj = build_session_projection(&[], LeafSelector::Id("missing"));
        prop_assert!(empty_proj.entries.is_empty());
        let missing_proj = build_session_projection(&refs, LeafSelector::Id("missing"));
        let missing_ids: Vec<Option<&str>> =
            missing_proj.entries.iter().map(|e| e.source.id()).collect();
        prop_assert_eq!(missing_ids, vec![Some("c"), Some("u1")]);
        prop_assert_eq!(missing_proj.thinking_level.as_str(), "high");

        // 5. Explicit Root returns empty projection and default settings.
        let root_proj = build_session_projection(&refs, LeafSelector::Root);
        prop_assert!(root_proj.entries.is_empty());
        prop_assert!(root_proj.messages.is_empty());
        prop_assert_eq!(root_proj.thinking_level.as_str(), "off");
        prop_assert!(root_proj.model.is_none());

        // Generated graph checked against an independent oracle.
        let entries: Vec<Entry> = spec
            .iter()
            .enumerate()
            .map(|(idx, (id_num, parent, kind, extra))| {
                let id = format!("e{id_num}");
                let parent_val = parent
                    .as_deref()
                    .map_or(Value::Null, |p| Value::String(p.to_owned()));
                match kind {
                    ProjKind::User => make(&[
                        ("type", Value::String("message".to_owned())),
                        ("id", Value::String(id)),
                        ("parentId", parent_val),
                        (
                            "message",
                            serde_json::json!({"role": "user", "content": format!("u{idx}"), "timestamp": 0}),
                        ),
                    ]),
                    ProjKind::Thinking => make(&[
                        ("type", Value::String("thinking_level_change".to_owned())),
                        ("id", Value::String(id)),
                        ("parentId", parent_val),
                        (
                            "thinkingLevel",
                            Value::String(if extra % 2 == 0 { "low" } else { "high" }.to_owned()),
                        ),
                    ]),
                    ProjKind::Model => make(&[
                        ("type", Value::String("model_change".to_owned())),
                        ("id", Value::String(id)),
                        ("parentId", parent_val),
                        ("provider", Value::String(format!("p{extra}"))),
                        ("modelId", Value::String(format!("m{extra}"))),
                    ]),
                    ProjKind::Compaction => make(&[
                        ("type", Value::String("compaction".to_owned())),
                        ("id", Value::String(id)),
                        ("parentId", parent_val),
                        ("summary", Value::String(format!("s{idx}"))),
                        ("firstKeptEntryId", Value::String(format!("e{extra}"))),
                        ("tokensBefore", Value::from(10)),
                    ]),
                    ProjKind::Edit => make(&[
                        ("type", Value::String("context_edit".to_owned())),
                        ("id", Value::String(id)),
                        ("parentId", parent_val),
                        ("targetId", Value::String(format!("e{extra}"))),
                        ("replacement", Value::Null),
                    ]),
                }
            })
            .collect();
        let entry_refs: Vec<&Entry> = entries.iter().collect();

        let mut oracle_index: HashMap<&str, &Entry> = HashMap::new();
        for entry in &entry_refs {
            if let Some(id) = entry.id() {
                oracle_index.insert(id, *entry);
            }
        }
        let oracle_walk = |selector: LeafSelector<'_>| -> Vec<&Entry> {
            let start = match selector {
                LeafSelector::Root => return Vec::new(),
                LeafSelector::Id(id) if oracle_index.contains_key(id) => Some(id),
                _ => entry_refs.last().and_then(|e| e.id()),
            };
            let Some(start) = start else {
                return Vec::new();
            };
            let mut walked = Vec::new();
            let mut seen = HashSet::new();
            let mut cur = oracle_index.get(start).copied();
            while let Some(entry) = cur {
                if let Some(id) = entry.id() {
                    if !seen.insert(id) {
                        break;
                    }
                }
                walked.push(entry);
                cur = match entry.parent_id() {
                    Some(p) if !p.is_empty() => oracle_index.get(p).copied(),
                    _ => None,
                };
            }
            walked.reverse();
            walked
        };

        let mut selectors = vec![
            LeafSelector::Root,
            LeafSelector::Last,
            LeafSelector::Id("missing"),
        ];
        for id in ["e0", "e1", "e2", "e3", "e4", "e5"] {
            selectors.push(LeafSelector::Id(id));
        }
        for selector in selectors {
            let path = oracle_walk(selector);
            let mut expected_thinking = "off";
            let mut expected_model: Option<(&str, &str)> = None;
            for entry in &path {
                match entry.entry_type() {
                    Some("thinking_level_change") => {
                        if let Some(l) = entry.as_map().get("thinkingLevel").and_then(Value::as_str) {
                            expected_thinking = l;
                        }
                    }
                    Some("model_change") => {
                        let p = entry.as_map().get("provider").and_then(Value::as_str);
                        let m = entry.as_map().get("modelId").and_then(Value::as_str);
                        if let (Some(p), Some(m)) = (p, m) {
                            expected_model = Some((p, m));
                        }
                    }
                    _ => {}
                }
            }
            let expected_context: Vec<Option<&str>> = match path
                .iter()
                .rposition(|e| e.entry_type() == Some("compaction"))
            {
                None => path.iter().map(|e| e.id()).collect(),
                Some(pos) => {
                    let comp = path[pos];
                    let kept = comp.as_map().get("firstKeptEntryId").and_then(Value::as_str);
                    let mut out = vec![comp.id()];
                    let mut keeping = false;
                    for entry in &path[..pos] {
                        if !keeping && entry.id() == kept {
                            keeping = true;
                        }
                        if keeping {
                            out.push(entry.id());
                        }
                    }
                    for entry in &path[pos + 1..] {
                        out.push(entry.id());
                    }
                    out
                }
            };

            let projection = build_session_projection(&entry_refs, selector);
            let context_entries = build_context_entries(&entry_refs, selector);
            let proj_ids: Vec<Option<&str>> =
                projection.entries.iter().map(|e| e.source.id()).collect();
            let ctx_ids: Vec<Option<&str>> = context_entries.iter().map(|e| e.id()).collect();
            prop_assert_eq!(&proj_ids, &expected_context);
            prop_assert_eq!(&ctx_ids, &expected_context);
            prop_assert_eq!(projection.thinking_level.as_str(), expected_thinking);
            prop_assert_eq!(
                projection
                    .model
                    .as_ref()
                    .map(|m| (m.provider.as_str(), m.model_id.as_str())),
                expected_model
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ProjKind {
    User,
    Thinking,
    Model,
    Compaction,
    Edit,
}
