//! `SESSION-INTEROP`: byte-exact fixtures written by ovo-session and the
//! two-direction replay of the interop vectors. See the generator's
//! Interoperability section for the protocol.

#![cfg(unix)]
// parity: SESSION-INTEROP
// parity: SESSION-EXPORT

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use ovo_agent::AgentMessage;
use ovo_session::{
    Entry, NewEntry, NewSessionOptions, Session, SessionManager, SessionStore, Sources,
};
use serde_json::{Map, Value, json};

use crate::manager_vectors::{Ctx, ReplaySources, decode, path_string, run_step, snapshot};
use crate::support::{encoded_root, first_diff, js_value_eq, substitute, vector_cases};

const T0: i64 = 1_767_323_045_678;

// ---------------------------------------------------------------------------------------------
// Deterministic fixture sources: clock base + 1 s per manually advanced op,
// counter uuids, fixed-shape uuidv7 session ids.
// ---------------------------------------------------------------------------------------------

struct FixtureSources {
    now: AtomicI64,
    counter: AtomicU64,
    v7counter: AtomicU64,
}

impl FixtureSources {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(T0),
            counter: AtomicU64::new(0),
            v7counter: AtomicU64::new(0),
        })
    }

    fn advance(&self) {
        self.now.fetch_add(1000, Ordering::SeqCst);
    }
}

impl Sources for FixtureSources {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::SeqCst)
    }

    fn random_uuid(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        let n = self.v7counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("019b7ca9-0000-7000-8000-{n:012x}")
    }
}

fn user(text: &str, timestamp: i64) -> AgentMessage {
    decode(
        &json!({ "role": "user", "content": text, "timestamp": timestamp }),
        "user message",
    )
}

fn assistant(text: &str, timestamp: i64) -> AgentMessage {
    decode(
        &json!({
            "role": "assistant",
            "content": [{ "type": "text", "text": text }],
            "api": "anthropic-messages",
            "provider": "anthropic",
            "model": "claude-test",
            "usage": usage_json(),
            "stopReason": "stop",
            "timestamp": timestamp,
        }),
        "assistant message",
    )
}

fn usage_json() -> Value {
    json!({
        "input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 2,
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 },
    })
}

/// Append `entry` and advance the fixture clock one second per op.
fn op(session: &mut Session, sources: &FixtureSources, entry: NewEntry) -> String {
    sources.advance();
    session.append(entry).expect("fixture append")
}

/// (a) `every-type`: every entry kind, a system message with sections and
/// tools, bash and custom roles, labels, a context edit, a compaction, a
/// branch summary and a second branch.
fn build_every_type(session: &mut Session, sources: &FixtureSources) -> String {
    op(
        session,
        sources,
        NewEntry::Message(decode(
            &json!({
                "role": "system",
                "content": "Base.",
                "sections": { "preamble": "P", "tools": "T" },
                "toolsAdded": [{
                    "name": "read",
                    "description": "read tool",
                    "parameters": { "type": "object", "properties": {} },
                }],
                "timestamp": 5,
            }),
            "system message",
        )),
    );
    op(
        session,
        sources,
        NewEntry::ModelChange {
            provider: "anthropic".to_owned(),
            model_id: "claude-test".to_owned(),
        },
    );
    op(
        session,
        sources,
        NewEntry::ThinkingLevelChange {
            thinking_level: "high".to_owned(),
        },
    );
    let u1 = op(session, sources, NewEntry::Message(user("hello", 1)));
    let a1 = op(session, sources, NewEntry::Message(assistant("hi", 2)));
    op(
        session,
        sources,
        NewEntry::Message(decode(
            &json!({
                "role": "toolResult",
                "toolCallId": "call-1",
                "toolName": "read",
                "content": [{ "type": "text", "text": "tool output" }],
                "details": { "lines": 3 },
                "isError": false,
                "timestamp": 3,
            }),
            "tool result",
        )),
    );
    op(
        session,
        sources,
        NewEntry::Message(decode(
            &json!({
                "role": "bashExecution",
                "command": "pwd",
                "output": "/p",
                "exitCode": 0,
                "cancelled": false,
                "truncated": false,
                "timestamp": 9,
            }),
            "bash execution",
        )),
    );
    op(
        session,
        sources,
        NewEntry::CustomMessage {
            custom_type: "ext".to_owned(),
            content: decode(&json!("from ext"), "content"),
            display: true,
            details: Some(json!({ "a": 1 })),
        },
    );
    op(
        session,
        sources,
        NewEntry::Custom {
            custom_type: "state".to_owned(),
            data: Some(json!([1, 2])),
        },
    );
    op(
        session,
        sources,
        NewEntry::Usage {
            kind: "cache_warm".to_owned(),
            provider: "anthropic".to_owned(),
            model: "claude-test".to_owned(),
            usage: decode(&usage_json(), "usage"),
            note: Some("n".to_owned()),
        },
    );
    op(
        session,
        sources,
        NewEntry::Label {
            target_id: u1.clone(),
            label: Some("start".to_owned()),
        },
    );
    op(
        session,
        sources,
        NewEntry::ContextEdit {
            target_id: a1.clone(),
            replacement: Some(json!("hi (edited)")),
        },
    );
    op(
        session,
        sources,
        NewEntry::SessionInfo {
            name: "ovo named".to_owned(),
        },
    );
    op(
        session,
        sources,
        NewEntry::Compaction {
            summary: "ovo summary".to_owned(),
            first_kept_entry_id: Some(a1.clone()),
            tokens_before: 42,
            details: Some(json!({ "readFiles": [] })),
            from_hook: None,
            usage: None,
        },
    );
    op(
        session,
        sources,
        NewEntry::BranchSummary {
            branch_from_id: Some(u1.clone()),
            summary: "left a branch".to_owned(),
            details: None,
            from_hook: Some(false),
            usage: None,
        },
    );
    op(
        session,
        sources,
        NewEntry::Message(user("on the new branch", 10)),
    );
    u1
}

fn export_tail(parent: Option<&str>, timestamp: &str) -> Entry {
    let mut map = Map::new();
    map.insert("type".to_owned(), Value::String("custom".to_owned()));
    map.insert(
        "customType".to_owned(),
        Value::String("export.share".to_owned()),
    );
    map.insert("id".to_owned(), Value::String("tail0001".to_owned()));
    map.insert(
        "parentId".to_owned(),
        parent.map_or(Value::Null, |parent| Value::String(parent.to_owned())),
    );
    map.insert("timestamp".to_owned(), Value::String(timestamp.to_owned()));
    map.insert(
        "data".to_owned(),
        json!({ "viewer": "export", "shared": true }),
    );
    Entry::from_map(map)
}

fn scrub(text: &str, root: &str, encoded: &str) -> String {
    text.replace(root, "$ROOT")
        .replace(encoded, "$ENCODED_ROOT")
}

fn fixture_path(kind: &str, name: &str) -> PathBuf {
    PathBuf::from(format!(
        "{}/tests/fixtures/interop/{kind}/{name}.jsonl",
        env!("CARGO_MANIFEST_DIR")
    ))
}

fn write_or_compare(path: &Path, text: &str) {
    if std::env::var("OVO_UPDATE_FIXTURES").is_ok() {
        fs::write(path, text).expect("write fixture");
    } else {
        let committed = fs::read_to_string(path).unwrap_or_else(|error| {
            panic!(
                "{}: {error} (run with OVO_UPDATE_FIXTURES=1)",
                path.display()
            )
        });
        assert_eq!(text, committed, "{}: fixture drift", path.display());
    }
}

#[test]
fn rust_written_fixtures_are_current() {
    // `every-type` and `branched` are the same session up to the branch.
    for name in ["every-type", "branched"] {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().canonicalize().expect("canonicalize");
        let root_text = path_string(&root);
        let encoded = encoded_root(&root_text);
        let sources = FixtureSources::new();
        let cwd = format!("{root_text}/project");
        let mut session = Session::new(
            &cwd,
            NewSessionOptions::default().with_id("ovo-every-type"),
            sources.clone(),
        )
        .expect("session");
        let mid = build_every_type(&mut session, &sources);
        if name == "branched" {
            sources.advance();
            session
                .create_branched_session(&mid)
                .expect("branched session");
        }
        let jsonl = session.to_jsonl().expect("jsonl");
        write_or_compare(
            &fixture_path("rust-written", name),
            &scrub(&jsonl, &root_text, &encoded),
        );
    }

    // `preserved`: a hand-written pi-style file with unknown types and
    // fields, loaded and appended to; everything survives verbatim.
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().canonicalize().expect("canonicalize");
    let root_text = path_string(&root);
    let encoded = encoded_root(&root_text);
    let hand_written = format!(
        concat!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"pi-legacy\",\"timestamp\":\"2026-01-01T00:00:00.000Z\",\"cwd\":\"{root}/project\",\"futureHeaderField\":1}}\n",
            "{{\"type\":\"message\",\"id\":\"u1\",\"parentId\":null,\"timestamp\":\"2026-01-01T00:00:01.000Z\",\"message\":{{\"role\":\"user\",\"content\":\"hi\",\"timestamp\":1,\"extra\":true}},\"extraEntry\":\"x\"}}\n",
            "{{\"type\":\"future_entry\",\"id\":\"f1\",\"parentId\":\"u1\",\"timestamp\":\"2026-01-01T00:00:02.000Z\",\"payload\":{{\"a\":1}}}}\n"
        ),
        root = root_text,
    );
    let records = ovo_session::parse_session_lines(&hand_written);
    let sources = FixtureSources::new();
    let cwd = format!("{root_text}/project");
    let mut session =
        Session::from_records(&cwd, NewSessionOptions::default(), records, sources.clone())
            .expect("load preserved");
    op(
        &mut session,
        &sources,
        NewEntry::Message(user("ovo appended", 300)),
    );
    let jsonl = session.to_jsonl().expect("jsonl");
    write_or_compare(
        &fixture_path("rust-written", "preserved"),
        &scrub(&jsonl, &root_text, &encoded),
    );

    // `exported-fork`: the bytes published by export_jsonl for a two-entry fork,
    // including one valid export-only tail.
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().canonicalize().expect("canonicalize");
    let root_text = path_string(&root);
    let encoded = encoded_root(&root_text);
    let sources = FixtureSources::new();
    let cwd = format!("{root_text}/project");
    let mut session = Session::new(
        &cwd,
        NewSessionOptions::default().with_id("ovo-exported-fork"),
        sources.clone(),
    )
    .expect("export session");
    let root_id = op(
        &mut session,
        &sources,
        NewEntry::Message(user("export root", 20)),
    );
    op(
        &mut session,
        &sources,
        NewEntry::Message(user("export sibling", 21)),
    );
    session.branch(&root_id).expect("branch export root");
    op(
        &mut session,
        &sources,
        NewEntry::Message(user("export fork", 22)),
    );
    let manager = SessionManager::in_memory(session);
    let output = root.join("published-export.jsonl");
    manager
        .export_jsonl(&root, &root, Some(&output), |parent, timestamp| {
            vec![export_tail(parent, timestamp)]
        })
        .expect("publish export fixture");
    let jsonl = fs::read_to_string(&output).expect("read published export");
    write_or_compare(
        &fixture_path("rust-written", "exported-fork"),
        &scrub(&jsonl, &root_text, &encoded),
    );
}

// ---------------------------------------------------------------------------------------------
// Vector replay
// ---------------------------------------------------------------------------------------------

/// The snapshot fields the interop comparison covers.
const SNAPSHOT_FIELDS: [&str; 12] = [
    "header",
    "leafId",
    "entryCount",
    "entries",
    "tree",
    "labels",
    "children",
    "sessionName",
    "branch",
    "contextEntries",
    "projection",
    "context",
];

fn compare_snapshot_fields(actual: &Value, expected: &Value, what: &str) {
    let actual = actual.as_object().expect("snapshot object");
    let expected = expected.as_object().expect("snapshot object");
    for field in SNAPSHOT_FIELDS {
        let a = actual.get(field).cloned().unwrap_or(Value::Null);
        let e = expected.get(field).cloned().unwrap_or(Value::Null);
        assert!(
            js_value_eq(&a, &e),
            "{what}.{field}: {}",
            first_diff(&a, &e, field).unwrap_or_default()
        );
    }
}

/// Snapshot step results (`ok` objects carrying `entries`).
fn snapshot_results(steps: &[Value]) -> Vec<&Map<String, Value>> {
    steps
        .iter()
        .filter_map(|step| step.get("ok").and_then(Value::as_object))
        .filter(|ok| ok.contains_key("entries"))
        .collect()
}

fn fresh_ctx(root: &Path) -> Ctx {
    let root_text = path_string(root);
    let sources = Arc::new(ReplaySources::new(Vec::new()));
    Ctx {
        root: root.to_path_buf(),
        encoded: encoded_root(&root_text),
        root_text,
        sources: sources.clone(),
        store: SessionStore::new(root.join("agent"), sources),
        managers: HashMap::new(),
        refs: HashMap::new(),
        written: HashMap::new(),
    }
}

fn scrubbed(text: &str, ctx: &Ctx) -> String {
    text.replace(&ctx.root_text, "$ROOT")
        .replace(&encoded_root(&ctx.root_text), "$ENCODED_ROOT")
}

#[test]
fn interop_vectors() {
    for case in vector_cases("vectors/session/interop.json") {
        let name = case
            .get("name")
            .and_then(Value::as_str)
            .expect("name")
            .to_owned();
        if let Some(rest) = name.strip_prefix("rust-to-pi/") {
            rust_to_pi(&case, rest);
        } else if let Some(rest) = name.strip_prefix("pi-to-rust/") {
            pi_to_rust(&case, rest);
        } else {
            panic!("unknown interop case {name}");
        }
    }
}

/// `rust-to-pi`: pi opened a Rust-written file and appended to it; Rust
/// reads back every snapshotted state.
fn rust_to_pi(case: &Value, fixture_name: &str) {
    let input = case.get("input").and_then(Value::as_object).expect("input");
    // (a) The committed fixture is byte-identical to what the scenario wrote.
    let steps = input.get("steps").and_then(Value::as_array).expect("steps");
    let write_step = steps
        .iter()
        .find(|step| step.get("op").and_then(Value::as_str) == Some("writeFile"))
        .expect("writeFile step");
    let written = write_step
        .get("content")
        .and_then(Value::as_str)
        .expect("content string");
    let fixture = fixture_path("rust-written", fixture_name);
    let committed = fs::read_to_string(&fixture).expect("read fixture");
    assert_eq!(
        written,
        committed,
        "{}: fixture mismatch",
        fixture.display()
    );

    // (b) Every snapshotted file text opens in Rust to the same state.
    let expected_steps = case
        .get("expected")
        .and_then(|e| e.get("steps"))
        .and_then(Value::as_array)
        .expect("expected steps");
    for (index, snap) in snapshot_results(expected_steps).iter().enumerate() {
        let file = snap
            .get("file")
            .and_then(Value::as_str)
            .expect("snapshot file");
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().canonicalize().expect("canonicalize");
        let ctx = fresh_ctx(&root);
        let text = substitute(
            &Value::String(file.to_owned()),
            &ctx.root_text,
            &ctx.encoded,
        );
        let text = text.as_str().expect("substituted").to_owned();
        let dir = root.join("sessions");
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("reopened.jsonl");
        fs::write(&path, &text).expect("write snapshot text");
        let mut options = ovo_session::OpenOptions::default();
        options.session_dir = Some(dir);
        let manager = ctx.store.open(&path, options).unwrap_or_else(|error| {
            panic!("{}: reopen snapshot {index}: {error}", case_name(case))
        });
        let actual = snapshot(&manager);
        let expected = substitute(
            &Value::Object((*snap).clone()),
            &ctx.root_text,
            &ctx.encoded,
        );
        compare_snapshot_fields(
            &actual,
            &expected,
            &format!("{} snapshot {index}", case_name(case)),
        );
    }
}

fn case_name(case: &Value) -> String {
    case.get("name")
        .and_then(Value::as_str)
        .unwrap_or("?")
        .to_owned()
}

/// `pi-to-rust`: Rust opens what pi wrote, appends `rustSteps` and the file
/// keeps pi's shape; pi reads the result back.
fn pi_to_rust(case: &Value, fixture_name: &str) {
    let input = case.get("input").and_then(Value::as_object).expect("input");
    let expected = case
        .get("expected")
        .and_then(Value::as_object)
        .expect("expected");
    let pi_steps = expected
        .get("pi")
        .and_then(|pi| pi.get("steps"))
        .and_then(Value::as_array)
        .expect("pi steps");
    let snapshots = snapshot_results(pi_steps);
    let last = snapshots.last().expect("a pi snapshot");

    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().canonicalize().expect("canonicalize");
    let mut ctx = fresh_ctx(&root);
    let file = last
        .get("file")
        .and_then(Value::as_str)
        .expect("pi snapshot file");
    let text = substitute(
        &Value::String(file.to_owned()),
        &ctx.root_text,
        &ctx.encoded,
    );
    let text = text.as_str().expect("substituted").to_owned();
    let dir = root.join("sessions");
    fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join(format!("{fixture_name}.jsonl"));
    fs::write(&path, &text).expect("write pi file");

    // Rust opens what pi wrote: the snapshot matches pi's own.
    let mut options = ovo_session::OpenOptions::default();
    options.session_dir = Some(dir.clone());
    let manager = ctx
        .store
        .open(&path, options)
        .unwrap_or_else(|error| panic!("{}: open pi file: {error}", case_name(case)));
    let actual = snapshot(&manager);
    let expected_snap = substitute(
        &Value::Object((*last).clone()),
        &ctx.root_text,
        &ctx.encoded,
    );
    compare_snapshot_fields(
        &actual,
        &expected_snap,
        &format!("{} opened", case_name(case)),
    );
    ctx.managers.insert("r".to_owned(), manager);

    // Apply the rust steps through the same op vocabulary; no uuidv7 may be
    // consumed by appends.
    let rust_steps = input
        .get("rustSteps")
        .and_then(Value::as_array)
        .expect("rustSteps");
    for (index, step) in rust_steps.iter().enumerate() {
        let step = step.as_object().expect("step object");
        let at = step.get("at").and_then(Value::as_i64).expect("at");
        ctx.sources.now.store(at, Ordering::SeqCst);
        let outcome = run_step(step, &mut ctx);
        assert!(
            outcome.is_ok(),
            "{} rustStep {index} ({}): {}",
            case_name(case),
            step.get("op").and_then(Value::as_str).unwrap_or("?"),
            outcome.err().map(|e| e.message).unwrap_or_default()
        );
        assert!(
            ctx.sources.uuidv7.lock().unwrap().is_empty(),
            "{} rustStep {index}: no uuidv7 may be consumed",
            case_name(case)
        );
    }

    // The resulting file scrubs to the committed fixture, byte for byte.
    let result_text = fs::read_to_string(&path).expect("read result file");
    let scrubbed_text = scrubbed(&result_text, &ctx);
    let fixture = fixture_path("rust-appended", fixture_name);
    write_or_compare(&fixture, &scrubbed_text);
    let committed = fs::read_to_string(&fixture).expect("read rust-appended fixture");
    assert_eq!(
        scrubbed_text,
        committed,
        "{}: rust-appended drift",
        case_name(case)
    );

    // piReadsRust must exist; Rust reads that file to pi's snapshot.
    let reads = expected.get("piReadsRust").unwrap_or(&Value::Null);
    assert!(
        !reads.is_null(),
        "{}: piReadsRust is null — run the two-step regeneration: \
         generator → OVO_UPDATE_FIXTURES=1 cargo test -p ovo-session --test it interop → generator",
        case_name(case)
    );
    let read_steps = reads
        .get("expected")
        .and_then(|e| e.get("steps"))
        .and_then(Value::as_array)
        .expect("piReadsRust steps");
    let read_snapshots = snapshot_results(read_steps);
    let read_last = read_snapshots.last().expect("piReadsRust snapshot");
    // Rust re-opens the fixture text itself.
    let temp2 = tempfile::tempdir().expect("tempdir");
    let root2 = temp2.path().canonicalize().expect("canonicalize");
    let ctx2 = fresh_ctx(&root2);
    let read_text = substitute(
        &Value::String(committed.clone()),
        &ctx2.root_text,
        &ctx2.encoded,
    );
    let read_text = read_text.as_str().expect("substituted").to_owned();
    let dir2 = root2.join("sessions");
    fs::create_dir_all(&dir2).expect("mkdir");
    let path2 = dir2.join(format!("{fixture_name}.jsonl"));
    fs::write(&path2, &read_text).expect("write fixture copy");
    let mut options2 = ovo_session::OpenOptions::default();
    options2.session_dir = Some(dir2);
    let manager2 = ctx2
        .store
        .open(&path2, options2)
        .unwrap_or_else(|error| panic!("{}: reopen rust-appended: {error}", case_name(case)));
    let actual2 = snapshot(&manager2);
    let expected2 = substitute(
        &Value::Object((*read_last).clone()),
        &ctx2.root_text,
        &ctx2.encoded,
    );
    compare_snapshot_fields(
        &actual2,
        &expected2,
        &format!("{} piReadsRust", case_name(case)),
    );
}
