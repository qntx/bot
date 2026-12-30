// Ported from earendil-works/pi packages/coding-agent/test/session-manager/build-context.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/custom-session-id.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/labels.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/load-entries.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/save-entry.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/session-manager/tree-traversal.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/8989-fork-compaction-label-boundary.test.ts (MIT).
//! Unit tests for the in-memory session model, mirroring the upstream
//! `session-manager/*.test.ts` cases that express in-memory.

#![expect(clippy::indexing_slicing, reason = "test code asserts freely")]
use ovo_ai::types::content::TextOrBlocksWithImages;
use serde_json::{Value, json};

use crate::projection::LeafSelector;
use crate::session::{NewEntry, NewSessionOptions, Session};
use crate::test_support::{TestSources, user_entry};

fn session() -> Session {
    Session::new(
        "/repo",
        NewSessionOptions::default(),
        TestSources::start(1_735_689_600_000),
    )
    .unwrap()
}

fn session_with_entries(records: Vec<Value>) -> Session {
    Session::from_records(
        "/repo",
        NewSessionOptions::default(),
        records,
        TestSources::start(1_735_689_600_000),
    )
    .unwrap()
}

mod custom_session_id {
    use super::*;

    #[test]
    fn uses_the_provided_id() {
        let session = Session::new(
            "/repo",
            NewSessionOptions::default().with_id("memory-session-id"),
            TestSources::start(0),
        )
        .unwrap();
        assert_eq!(session.session_id(), "memory-session-id");
        assert_eq!(session.header().id(), "memory-session-id");
    }

    #[test]
    fn allows_interior_punctuation() {
        let session = Session::new(
            "/repo",
            NewSessionOptions::default().with_id("abc-123_def.456"),
            TestSources::start(0),
        )
        .unwrap();
        assert_eq!(session.session_id(), "abc-123_def.456");
    }

    #[test]
    fn rejects_invalid_ids() {
        for id in [
            "", "-abc", "abc-", "_abc", "abc_", ".abc", "abc.", "abc/def", "abc\\def", "abc def",
        ] {
            let result = Session::new(
                "/repo",
                NewSessionOptions::default().with_id(id),
                TestSources::start(0),
            );
            assert!(result.is_err(), "id {id} must be rejected");
        }
    }

    #[test]
    fn generates_uuid_v7_by_default() {
        let session = session();
        assert!(
            session
                .session_id()
                .ends_with("-0000-7000-8000-000000000000")
        );
        assert_eq!(session.header().id(), session.session_id());
    }

    #[test]
    fn relative_cwd_is_rejected() {
        let result = Session::new(
            "relative",
            NewSessionOptions::default(),
            TestSources::start(0),
        );
        assert!(result.is_err());
    }

    #[test]
    fn header_key_order_and_version() {
        let session = session();
        let keys: Vec<&str> = session
            .header()
            .as_map()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["type", "version", "id", "timestamp", "cwd"]);
        assert_eq!(session.header().version(), Some(&json!(3)));
        assert_eq!(
            session.header().timestamp(),
            Some("2025-01-01T00:00:00.000Z")
        );
    }
}

mod save_entry {
    use super::*;

    #[test]
    fn message_key_order_and_parent_chain() {
        let mut session = session();
        let first = user_entry(&mut session, "hello");
        let second = user_entry(&mut session, "world");
        assert_eq!(session.leaf_id(), Some(second.as_str()));
        let entry = session.entry(&second).unwrap();
        let keys: Vec<&str> = entry.as_map().keys().map(String::as_str).collect();
        assert_eq!(keys, ["type", "id", "parentId", "timestamp", "message"]);
        assert_eq!(entry.parent_id(), Some(first.as_str()));
        assert_eq!(entry.timestamp(), Some("2025-01-01T00:00:00.000Z"));
        let root = session.entry(&first).unwrap();
        assert_eq!(root.as_map().get("parentId"), Some(&Value::Null));
    }

    #[test]
    fn usage_note_only_when_non_empty() {
        let mut session = session();
        let usage = ovo_ai::types::usage::Usage::default();
        let id = session
            .append(NewEntry::Usage {
                kind: "cache_warm".to_owned(),
                provider: "anthropic".to_owned(),
                model: "claude".to_owned(),
                usage,
                note: Some(String::new()),
            })
            .unwrap();
        assert!(session.entry(&id).unwrap().as_map().get("note").is_none());
        let id_with_note = session
            .append(NewEntry::Usage {
                kind: "cache_warm".to_owned(),
                provider: "anthropic".to_owned(),
                model: "claude".to_owned(),
                usage,
                note: Some("warming".to_owned()),
            })
            .unwrap();
        assert_eq!(
            session.entry(&id_with_note).unwrap().as_map().get("note"),
            Some(&json!("warming"))
        );
    }

    #[test]
    fn session_info_sanitizes_line_breaks() {
        let mut session = session();
        let id = session
            .append(NewEntry::SessionInfo {
                name: "  a\r\n\r\nb  ".to_owned(),
            })
            .unwrap();
        assert_eq!(
            session.entry(&id).unwrap().as_map().get("name"),
            Some(&json!("a b"))
        );
        assert_eq!(session.session_name().as_deref(), Some("a b"));
    }

    #[test]
    fn custom_entry_key_order() {
        let mut session = session();
        let id = session
            .append(NewEntry::Custom {
                custom_type: "ext".to_owned(),
                data: Some(json!({"x": 1})),
            })
            .unwrap();
        let keys: Vec<&str> = session
            .entry(&id)
            .unwrap()
            .as_map()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            ["type", "customType", "data", "id", "parentId", "timestamp"]
        );
    }

    #[test]
    fn to_jsonl_round_trip() {
        let mut session = session();
        user_entry(&mut session, "hello");
        let jsonl = session.to_jsonl().unwrap();
        assert!(jsonl.ends_with('\n'));
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("{\"type\":\"session\""));
        assert!(lines[1].contains("\"content\":\"hello\""), "{}", lines[1]);
    }
}

mod tree_traversal {
    use super::*;

    #[test]
    fn branch_path_follows_parents() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        let b = user_entry(&mut session, "b");
        let c = user_entry(&mut session, "c");
        let path = session.branch_path(None);
        let ids: Vec<&str> = path.iter().filter_map(|e| e.id()).collect();
        assert_eq!(ids, [a.as_str(), b.as_str(), c.as_str()]);
    }

    #[test]
    fn branch_moves_leaf_and_new_appends_chain() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        let b = user_entry(&mut session, "b");
        session.branch(&a).unwrap();
        let c = user_entry(&mut session, "c");
        assert_eq!(session.entry(&c).unwrap().parent_id(), Some(a.as_str()));
        let path = session.branch_path(None);
        let ids: Vec<&str> = path.iter().filter_map(|e| e.id()).collect();
        assert_eq!(ids, [a.as_str(), c.as_str()]);
        // `b` is not on the active branch.
        assert!(!ids.contains(&b.as_str()));
    }

    #[test]
    fn branch_unknown_id_fails() {
        let mut session = session();
        assert!(session.branch("missing").is_err());
    }

    #[test]
    fn reset_leaf_starts_new_root() {
        let mut session = session();
        user_entry(&mut session, "a");
        session.reset_leaf();
        let b = user_entry(&mut session, "b");
        assert_eq!(session.entry(&b).unwrap().parent_id(), None);
    }

    #[test]
    fn children_in_insertion_order() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        let b = user_entry(&mut session, "b");
        session.branch(&a).unwrap();
        let c = user_entry(&mut session, "c");
        let children = session.children(&a);
        let ids: Vec<&str> = children.iter().filter_map(|e| e.id()).collect();
        assert_eq!(ids, [b.as_str(), c.as_str()]);
    }

    #[test]
    fn tree_roots_orphans_and_sorting() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        let b = user_entry(&mut session, "b");
        let tree = session.tree();
        assert_eq!(tree.roots().len(), 1);
        let root = tree.node(tree.roots()[0]).unwrap();
        assert_eq!(root.entry.id(), Some(a.as_str()));
        assert_eq!(root.children.len(), 1);
        let child = tree.node(root.children[0]).unwrap();
        assert_eq!(child.entry.id(), Some(b.as_str()));
    }

    #[test]
    fn branch_path_breaks_cycles() {
        // Regression guard: a self-parented or cyclic file must terminate.
        let records = vec![
            json!({"type": "session", "version": 3, "id": "s", "timestamp": "2025-01-01T00:00:00.000Z", "cwd": "/repo"}),
            json!({"type": "message", "id": "a", "parentId": "a", "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
        ];
        let session = session_with_entries(records);
        let path = session.branch_path(Some("a"));
        assert_eq!(path.len(), 1);
    }
}

mod labels {
    use super::*;

    #[test]
    fn set_and_clear() {
        let mut session = session();
        let target = user_entry(&mut session, "a");
        session
            .append(NewEntry::Label {
                target_id: target.clone(),
                label: Some("mark".to_owned()),
            })
            .unwrap();
        assert_eq!(session.label(&target), Some("mark"));
        session
            .append(NewEntry::Label {
                target_id: target.clone(),
                label: None,
            })
            .unwrap();
        assert_eq!(session.label(&target), None);
    }

    #[test]
    fn empty_string_clears() {
        let mut session = session();
        let target = user_entry(&mut session, "a");
        session
            .append(NewEntry::Label {
                target_id: target.clone(),
                label: Some("mark".to_owned()),
            })
            .unwrap();
        session
            .append(NewEntry::Label {
                target_id: target.clone(),
                label: Some(String::new()),
            })
            .unwrap();
        assert_eq!(session.label(&target), None);
    }

    #[test]
    fn unknown_target_fails() {
        let mut session = session();
        let result = session.append(NewEntry::Label {
            target_id: "missing".to_owned(),
            label: Some("x".to_owned()),
        });
        assert!(result.is_err());
    }

    #[test]
    fn replayed_on_load_in_file_order() {
        let records = vec![
            json!({"type": "session", "version": 3, "id": "s", "timestamp": "t", "cwd": "/repo"}),
            json!({"type": "message", "id": "a", "parentId": null, "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
            json!({"type": "label", "id": "l1", "parentId": "a", "timestamp": "t1", "targetId": "a", "label": "one"}),
            json!({"type": "label", "id": "l2", "parentId": "l1", "timestamp": "t2", "targetId": "a"}),
        ];
        let session = session_with_entries(records);
        // The keyless second label entry clears the label.
        assert_eq!(session.label("a"), None);
    }

    #[test]
    fn label_on_tree_node() {
        let mut session = session();
        let target = user_entry(&mut session, "a");
        session
            .append(NewEntry::Label {
                target_id: target,
                label: Some("mark".to_owned()),
            })
            .unwrap();
        let tree = session.tree();
        let root = tree.node(tree.roots()[0]).unwrap();
        assert_eq!(root.label, Some("mark"));
        assert_eq!(root.label_timestamp, Some("2025-01-01T00:00:00.000Z"));
    }
}

mod load_entries {
    use super::*;

    fn header() -> Value {
        json!({"type": "session", "version": 3, "id": "s", "timestamp": "t", "cwd": "/repo"})
    }

    #[test]
    fn adopts_records_with_header() {
        let records = vec![
            header(),
            json!({"type": "message", "id": "a", "parentId": null, "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
        ];
        let session = session_with_entries(records);
        assert_eq!(session.session_id(), "s");
        assert_eq!(session.entry_count(), 1);
        assert_eq!(session.leaf_id(), Some("a"));
    }

    #[test]
    fn drops_non_object_records() {
        let records = vec![
            header(),
            json!(5),
            json!("text"),
            json!({"type": "message", "id": "a", "parentId": null, "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
        ];
        let session = session_with_entries(records);
        assert_eq!(session.entry_count(), 1);
    }

    #[test]
    fn rejects_unsupported_versions() {
        for version in [json!(1), json!(2), json!(2.5)] {
            let mut records = vec![header()];
            records[0]
                .as_object_mut()
                .unwrap()
                .insert("version".to_owned(), version);
            let result = Session::from_records(
                "/repo",
                NewSessionOptions::default(),
                records,
                TestSources::start(0),
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn missing_version_is_v1_message() {
        let mut header = header();
        header.as_object_mut().unwrap().shift_remove("version");
        let result = Session::from_records(
            "/repo",
            NewSessionOptions::default(),
            vec![header],
            TestSources::start(0),
        );
        let error = result.err().unwrap();
        assert!(
            error.to_string().contains("1 (no version field)"),
            "{error}"
        );
    }

    #[test]
    fn headerless_records_adopted_under_new_header() {
        let records = vec![
            json!({"type": "message", "id": "a", "parentId": null, "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
        ];
        let session = session_with_entries(records);
        assert_eq!(session.entry_count(), 1);
        assert_eq!(session.leaf_id(), Some("a"));
        assert_ne!(session.session_id(), "a");
    }

    #[test]
    fn last_occurrence_wins_in_index() {
        let records = vec![
            header(),
            json!({"type": "custom", "id": "a", "parentId": null, "timestamp": "t", "customType": "x", "data": {"n": 1}}),
            json!({"type": "custom", "id": "a", "parentId": null, "timestamp": "t", "customType": "x", "data": {"n": 2}}),
        ];
        let session = session_with_entries(records);
        assert_eq!(session.entry_count(), 1);
        assert_eq!(
            session.entry("a").unwrap().as_map().get("data"),
            Some(&json!({"n": 2}))
        );
    }

    #[test]
    fn entries_excludes_extra_session_objects() {
        let records = vec![
            header(),
            json!({"type": "session", "version": 3, "id": "other", "timestamp": "t", "cwd": "/repo"}),
            json!({"type": "message", "id": "a", "parentId": null, "timestamp": "t", "message": {"role": "user", "content": "x", "timestamp": 0}}),
        ];
        let session = session_with_entries(records);
        assert_eq!(session.entries().count(), 1);
        // But both lines persist for serialization.
        assert!(session.to_jsonl().unwrap().contains("\"id\":\"other\""));
    }
}

mod build_context {
    use super::*;
    use crate::projection::build_session_context;

    fn entries_of(session: &Session) -> Vec<&crate::entry::Entry> {
        session.entries().collect()
    }

    #[test]
    fn settings_from_thinking_and_model_entries() {
        let mut session = session();
        session
            .append(NewEntry::ThinkingLevelChange {
                thinking_level: "high".to_owned(),
            })
            .unwrap();
        session
            .append(NewEntry::ModelChange {
                provider: "anthropic".to_owned(),
                model_id: "claude".to_owned(),
            })
            .unwrap();
        let context = session.build_session_context();
        assert_eq!(context.thinking_level, "high");
        let model = context.model.unwrap();
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude");
    }

    #[test]
    fn assistant_message_sets_model() {
        let mut session = session();
        let assistant = json!({"role": "assistant", "content": [], "api": "anthropic-messages",
            "provider": "anthropic", "model": "claude-x", "usage": {"input": 0, "output": 0,
            "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0,
            "cacheRead": 0, "cacheWrite": 0, "total": 0}}, "stopReason": "stop", "timestamp": 0});
        let message: ovo_agent::AgentMessage =
            ovo_ai::json::from_str(&assistant.to_string()).unwrap();
        session.append(NewEntry::Message(message)).unwrap();
        let entries = entries_of(&session);
        let context = build_session_context(&entries, LeafSelector::Last);
        assert_eq!(context.model.unwrap().model_id, "claude-x");
    }

    #[test]
    fn custom_message_projects_with_defaults() {
        let mut session = session();
        session
            .append(NewEntry::CustomMessage {
                custom_type: "ext".to_owned(),
                content: TextOrBlocksWithImages::Text("hi".to_owned()),
                display: true,
                details: None,
            })
            .unwrap();
        let context = session.build_session_context();
        assert_eq!(context.messages.len(), 1);
        let message = &context.messages[0];
        assert_eq!(message.role(), Some("custom"));
        assert_eq!(message.as_map().get("customType"), Some(&json!("ext")));
        assert_eq!(
            message.as_map().get("timestamp"),
            Some(&json!(1_735_689_600_000i64))
        );
    }

    #[test]
    fn compaction_replaces_summarized_entries() {
        let mut session = session();
        user_entry(&mut session, "old");
        let kept = user_entry(&mut session, "kept");
        session
            .append(NewEntry::Compaction {
                summary: "summary".to_owned(),
                first_kept_entry_id: Some(kept),
                tokens_before: 100,
                details: None,
                usage: None,
                from_hook: None,
            })
            .unwrap();
        user_entry(&mut session, "after");
        let context = session.build_session_context();
        let roles: Vec<Option<&str>> = context.messages.iter().map(|m| m.role()).collect();
        assert_eq!(
            roles,
            [Some("compactionSummary"), Some("user"), Some("user")]
        );
        // The summarized "old" message is gone.
        assert!(
            !context
                .messages
                .iter()
                .filter_map(|m| m.as_map().get("content").and_then(Value::as_str))
                .any(|text| text == "old")
        );
    }

    #[test]
    fn context_edit_replaces_content() {
        let mut session = session();
        let target = user_entry(&mut session, "original");
        session
            .append(NewEntry::ContextEdit {
                target_id: target,
                replacement: Some(json!("edited")),
            })
            .unwrap();
        let context = session.build_session_context();
        let contents: Vec<&Value> = context
            .messages
            .iter()
            .filter_map(|m| m.as_map().get("content"))
            .collect();
        assert_eq!(contents, [&json!("edited")]);
    }

    #[test]
    fn context_edit_null_omits() {
        let mut session = session();
        let target = user_entry(&mut session, "original");
        user_entry(&mut session, "other");
        session
            .append(NewEntry::ContextEdit {
                target_id: target,
                replacement: None,
            })
            .unwrap();
        let context = session.build_session_context();
        let contents: Vec<&str> = context
            .messages
            .iter()
            .filter_map(|m| m.as_map().get("content").and_then(Value::as_str))
            .collect();
        assert_eq!(contents, ["other"]);
    }

    #[test]
    fn custom_role_message_is_not_editable() {
        // sm.ts: editability is `custom_message` entries or `message` entries
        // with role user/assistant/toolResult — a `message` whose role is
        // "custom" contributes no editable model content.
        let target_id = "m1";
        let mut session = session_with_entries(vec![json!({
            "type": "message", "id": target_id, "parentId": null,
            "timestamp": "2025-01-01T00:00:00.000Z",
            "message": {"role": "custom", "customType": "x", "content": "c", "display": true}
        })]);
        assert!(matches!(
            session.append(NewEntry::ContextEdit {
                target_id: target_id.to_owned(),
                replacement: None
            }),
            Err(crate::session::AppendError::NotEditable(_))
        ));
    }

    #[test]
    fn context_edit_validation() {
        let mut session = session();
        let target = user_entry(&mut session, "original");
        // Not a string/array.
        assert!(
            session
                .append(NewEntry::ContextEdit {
                    target_id: target.clone(),
                    replacement: Some(json!(42)),
                })
                .is_err()
        );
        // Unknown target.
        assert!(
            session
                .append(NewEntry::ContextEdit {
                    target_id: "missing".to_owned(),
                    replacement: Some(json!("x")),
                })
                .is_err()
        );
        // Off the active branch.
        session.branch(&target).unwrap();
        let other = user_entry(&mut session, "other");
        session.branch(&target).unwrap();
        assert!(
            session
                .append(NewEntry::ContextEdit {
                    target_id: other,
                    replacement: Some(json!("x")),
                })
                .is_err()
        );
    }

    #[test]
    fn branch_summary_projects() {
        let mut session = session();
        user_entry(&mut session, "work");
        session
            .append(NewEntry::BranchSummary {
                branch_from_id: None,
                summary: "what happened".to_owned(),
                details: None,
                usage: None,
                from_hook: None,
            })
            .unwrap();
        let context = session.build_session_context();
        let summary = context
            .messages
            .iter()
            .find(|m| m.role() == Some("branchSummary"))
            .unwrap();
        assert_eq!(
            summary.as_map().get("summary"),
            Some(&json!("what happened"))
        );
    }

    fn entry_of(value: &Value) -> crate::entry::Entry {
        crate::entry::Entry::from_map(value.as_object().cloned().unwrap())
    }

    fn user_record(id: &str, parent_id: Option<&str>, text: &str) -> crate::entry::Entry {
        entry_of(&json!({
            "type": "message",
            "id": id,
            "parentId": parent_id,
            "timestamp": "2025-01-01T00:00:00.000Z",
            "message": {"role": "user", "content": text, "timestamp": 1}
        }))
    }

    fn assistant_record(id: &str, parent_id: Option<&str>, text: &str) -> crate::entry::Entry {
        entry_of(&json!({
            "type": "message",
            "id": id,
            "parentId": parent_id,
            "timestamp": "2025-01-01T00:00:00.000Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
                "api": "anthropic-messages",
                "provider": "anthropic",
                "model": "claude-sonnet-4-5",
                "usage": {
                    "input": 100, "output": 50, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 150,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
                },
                "stopReason": "stop",
                "timestamp": 1
            }
        }))
    }

    fn compaction_record(
        id: &str,
        parent_id: Option<&str>,
        summary: &str,
        first_kept: &str,
    ) -> crate::entry::Entry {
        entry_of(&json!({
            "type": "compaction",
            "id": id,
            "parentId": parent_id,
            "timestamp": "2025-01-01T00:00:00.000Z",
            "summary": summary,
            "firstKeptEntryId": first_kept,
            "tokensBefore": 1000
        }))
    }

    #[test]
    fn build_session_context_without_compaction_loads_all_messages() {
        // Ports compaction.test.ts L431-L444.
        let entries = [
            user_record("u1", None, "1"),
            assistant_record("a1", Some("u1"), "a"),
            user_record("u2", Some("a1"), "2"),
            assistant_record("a2", Some("u2"), "b"),
        ];
        let refs: Vec<&crate::entry::Entry> = entries.iter().collect();
        let loaded = crate::projection::build_session_projection(&refs, LeafSelector::Last);
        assert_eq!(loaded.messages.len(), 4);
        assert_eq!(loaded.thinking_level, "off");
        let model = loaded.model.unwrap();
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude-sonnet-4-5");
    }

    #[test]
    fn build_session_context_single_multiple_and_keep_all_compactions() {
        // Ports compaction.test.ts L446-L500.
        let single = [
            user_record("u1", None, "1"),
            assistant_record("a1", Some("u1"), "a"),
            user_record("u2", Some("a1"), "2"),
            assistant_record("a2", Some("u2"), "b"),
            compaction_record("c", Some("a2"), "Summary of 1,a,2,b", "u2"),
            user_record("u3", Some("c"), "3"),
            assistant_record("a3", Some("u3"), "c"),
        ];
        let single_refs: Vec<&crate::entry::Entry> = single.iter().collect();
        let single_loaded =
            crate::projection::build_session_projection(&single_refs, LeafSelector::Last);
        assert_eq!(single_loaded.messages.len(), 5);
        assert_eq!(single_loaded.messages[0].role(), Some("compactionSummary"));
        assert!(
            single_loaded.messages[0]
                .as_map()
                .get("summary")
                .and_then(Value::as_str)
                .unwrap()
                .contains("Summary of 1,a,2,b")
        );

        let multiple = [
            user_record("u1", None, "1"),
            assistant_record("a1", Some("u1"), "a"),
            compaction_record("c1", Some("a1"), "First summary", "u1"),
            user_record("u2", Some("c1"), "2"),
            assistant_record("b", Some("u2"), "b"),
            user_record("u3", Some("b"), "3"),
            assistant_record("c", Some("u3"), "c"),
            compaction_record("c2", Some("c"), "Second summary", "u3"),
            user_record("u4", Some("c2"), "4"),
            assistant_record("d", Some("u4"), "d"),
        ];
        let multiple_refs: Vec<&crate::entry::Entry> = multiple.iter().collect();
        let multiple_loaded =
            crate::projection::build_session_projection(&multiple_refs, LeafSelector::Last);
        assert_eq!(multiple_loaded.messages.len(), 5);
        assert!(
            multiple_loaded.messages[0]
                .as_map()
                .get("summary")
                .and_then(Value::as_str)
                .unwrap()
                .contains("Second summary")
        );

        let keep_all = [
            user_record("u1", None, "1"),
            assistant_record("a1", Some("u1"), "a"),
            compaction_record("c1", Some("a1"), "First summary", "u1"),
            user_record("u2", Some("c1"), "2"),
            assistant_record("b", Some("u2"), "b"),
        ];
        let keep_all_refs: Vec<&crate::entry::Entry> = keep_all.iter().collect();
        assert_eq!(
            crate::projection::build_session_projection(&keep_all_refs, LeafSelector::Last)
                .messages
                .len(),
            5
        );
    }

    #[test]
    fn build_session_context_tracks_model_and_thinking_level_changes() {
        // Ports compaction.test.ts L502-L514.
        let entries = [
            user_record("u1", None, "1"),
            entry_of(&json!({
                "type": "model_change",
                "id": "mc",
                "parentId": "u1",
                "timestamp": "2025-01-01T00:00:00.000Z",
                "provider": "openai",
                "modelId": "gpt-4"
            })),
            assistant_record("a1", Some("mc"), "a"),
            entry_of(&json!({
                "type": "thinking_level_change",
                "id": "tl",
                "parentId": "a1",
                "timestamp": "2025-01-01T00:00:00.000Z",
                "thinkingLevel": "high"
            })),
        ];
        let refs: Vec<&crate::entry::Entry> = entries.iter().collect();
        let loaded = crate::projection::build_session_projection(&refs, LeafSelector::Last);
        let model = loaded.model.unwrap();
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude-sonnet-4-5");
        assert_eq!(loaded.thinking_level, "high");
    }
}

mod regression_8989 {
    use super::*;

    /// Regression test for github issue #8989: a compaction boundary
    /// pointing at a label must be re-chained to the entry after the label
    /// when a fork drops the label entries.
    #[test]
    fn fork_rechains_compaction_boundary_past_removed_label() {
        let mut session = session();
        let old = user_entry(&mut session, "old");
        let label = session
            .append(NewEntry::Label {
                target_id: old,
                label: Some("checkpoint".to_owned()),
            })
            .unwrap();
        let kept = user_entry(&mut session, "kept");
        let compaction = session
            .append(NewEntry::Compaction {
                summary: "summary".to_owned(),
                first_kept_entry_id: Some(label),
                tokens_before: 100,
                details: None,
                usage: None,
                from_hook: None,
            })
            .unwrap();
        let leaf = user_entry(&mut session, "after");

        session.create_branched_session(&leaf).unwrap();

        let entry = session.entry(&compaction).unwrap();
        assert_eq!(entry.as_map().get("firstKeptEntryId"), Some(&json!(kept)));
        let context = session.build_session_context();
        let projection: Vec<(Option<&str>, Option<&Value>)> = context
            .messages
            .iter()
            .map(|m| {
                (
                    m.role(),
                    m.as_map()
                        .get("summary")
                        .or_else(|| m.as_map().get("content")),
                )
            })
            .collect();
        assert_eq!(
            projection,
            [
                (Some("compactionSummary"), Some(&json!("summary"))),
                (Some("user"), Some(&json!("kept"))),
                (Some("user"), Some(&json!("after"))),
            ]
        );
    }
}

mod branch_copy {
    use super::*;

    #[test]
    fn copied_entries_rechain_parents() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        let b = user_entry(&mut session, "b");
        session.branch(&a).unwrap();
        let c = user_entry(&mut session, "c");
        session.create_branched_session(&c).unwrap();
        // The branch contains only a and c; b is dropped.
        assert!(session.entry(&b).is_none());
        let path = session.branch_path(None);
        let ids: Vec<&str> = path.iter().filter_map(|e| e.id()).collect();
        assert_eq!(ids, [a.as_str(), c.as_str()]);
    }

    #[test]
    fn labels_recopied_after_path() {
        let mut session = session();
        let a = user_entry(&mut session, "a");
        session
            .append(NewEntry::Label {
                target_id: a.clone(),
                label: Some("mark".to_owned()),
            })
            .unwrap();
        let b = user_entry(&mut session, "b");
        session.create_branched_session(&b).unwrap();
        assert_eq!(session.label(&a), Some("mark"));
        // The label entries come after the kept path.
        let jsonl = session.to_jsonl().unwrap();
        let label_position = jsonl.find("\"type\":\"label\"").unwrap();
        let b_position = jsonl.find("\"b\"").unwrap();
        assert!(label_position > b_position);
    }

    #[test]
    fn unknown_leaf_fails() {
        let mut session = session();
        assert!(session.create_branched_session("missing").is_err());
    }
}

/// `build-context.test.ts`: handles more entries after compaction than fit
/// in the call stack — the walk and the tree build are iterative and linear.
#[test]
fn stress_entries_after_compaction() {
    let mut records = vec![
        json!({
            "type": "message", "id": "1", "parentId": null,
            "timestamp": "2025-01-01T00:00:00.000Z",
            "message": {"role": "user", "content": "first", "timestamp": 1}
        }),
        json!({
            "type": "compaction", "id": "2", "parentId": "1",
            "timestamp": "2025-01-01T00:00:00.000Z",
            "summary": "Summary", "firstKeptEntryId": "1", "tokensBefore": 1000
        }),
    ];
    let mut parent = "2".to_owned();
    for i in 0..200_000 {
        let id = format!("c{i}");
        records.push(json!({
            "type": "custom", "id": id, "parentId": parent,
            "timestamp": "2025-01-01T00:00:00.000Z", "customType": "bulk"
        }));
        parent = id;
    }
    records.push(json!({
        "type": "message", "id": "last", "parentId": parent,
        "timestamp": "2025-01-01T00:00:00.000Z",
        "message": {"role": "user", "content": "last", "timestamp": 1}
    }));

    let entries: Vec<crate::entry::Entry> = records
        .iter()
        .filter_map(|value| value.as_object().cloned())
        .map(crate::entry::Entry::from_map)
        .collect();
    let refs: Vec<&crate::entry::Entry> = entries.iter().collect();
    let context_entries = crate::projection::build_context_entries(&refs, LeafSelector::Last);
    assert_eq!(context_entries.len(), 200_003);
    let context = crate::projection::build_session_context(&refs, LeafSelector::Last);
    let roles: Vec<&str> = context.messages.iter().filter_map(|m| m.role()).collect();
    assert_eq!(roles, ["compactionSummary", "user", "user"]);

    // The tree and the branch walk stay linear on the same shape.
    let session = session_with_entries(records);
    let tree = session.tree();
    assert_eq!(tree.nodes().len(), 200_003);
    assert_eq!(session.branch_path(None).len(), 200_003);
}
