//! Served-model cache-miss accounting over the current branch.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use ovo_agent::AgentMessage;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::provider::{ModelOverlay, overlay_models};
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::AnyModel;
use ovo_ai::types::usage::{Usage, UsageCost};
use ovo_config::SettingsManager;
use ovo_harness::{AgentSession, AgentSessionOptions, CacheWaste, CacheWasteError};
use ovo_session::{
    CreateOptions, EntryError, EntryKind, NewEntry, OpenOptions, SessionManager, SessionStore,
};
use ovo_testkit::faux::{FauxMessageOptions, FauxProvider, faux_assistant_message_with, faux_text};
use ovo_tools::LocalExecutor;
use serde_json::{Value, json};

use super::provider;
use super::support::VectorSources;

const HUGE_TOKENS: u64 = 10_000_000_000_000_000_000;

fn usage_with_total(
    input: u64,
    cache_read: u64,
    cache_write: u64,
    paid_rate: f64,
    read_rate: f64,
    total_tokens: u64,
) -> Usage {
    let input_cost = input as f64 * paid_rate / 1_000_000.0;
    let cache_write_cost = cache_write as f64 * paid_rate / 1_000_000.0;
    Usage {
        input,
        output: 1,
        cache_read,
        cache_write,
        total_tokens,
        cost: UsageCost {
            input: input_cost,
            output: 0.0,
            cache_read: cache_read as f64 * read_rate / 1_000_000.0,
            cache_write: cache_write_cost,
            total: input_cost + cache_write_cost,
            total_from_provider: Some(false),
        },
        cache_write1h: None,
        reasoning: None,
        image_output: None,
    }
}

fn usage_with_read_rate(
    input: u64,
    cache_read: u64,
    cache_write: u64,
    paid_rate: f64,
    read_rate: f64,
) -> Usage {
    usage_with_total(
        input,
        cache_read,
        cache_write,
        paid_rate,
        read_rate,
        input + cache_read + cache_write + 1,
    )
}

fn usage(input: u64, cache_read: u64, cache_write: u64, paid_rate: f64) -> Usage {
    usage_with_read_rate(input, cache_read, cache_write, paid_rate, 1.0)
}

fn sources() -> Arc<VectorSources> {
    Arc::new(VectorSources::new(
        5_000,
        VecDeque::from(["00000000-0000-7000-8000-000000000000".to_owned()]),
    ))
}

fn assert_total_is_wide_sum(waste: &CacheWaste) {
    let wide_sum = waste
        .misses
        .values()
        .map(|miss| u128::from(miss.missed_tokens))
        .sum::<u128>();
    assert_eq!(
        u128::from(waste.missed_tokens),
        wide_sum,
        "successful totals must equal the wide sum of their entries"
    );
}

fn rewrite_session_line(
    path: &Path,
    needle: &str,
    occurrence: usize,
    rewrite: impl FnOnce(&mut Value),
) {
    let text = fs::read_to_string(path).expect("session text");
    let mut lines = text.lines().map(str::to_owned).collect::<Vec<_>>();
    let mut seen = 0;
    let line = lines
        .iter_mut()
        .find(|line| {
            if line.contains(needle) {
                seen += 1;
                seen == occurrence
            } else {
                false
            }
        })
        .expect("session line");
    let mut value: Value = serde_json::from_str(line).expect("session json");
    rewrite(&mut value);
    *line = ovo_ai::json::to_string(&value).expect("rewrite json");
    fs::write(path, format!("{}\n", lines.join("\n"))).expect("rewrite session");
}

fn assistant(
    requested_model: &str,
    response_model: Option<&str>,
    timestamp: i64,
    usage: Usage,
) -> AssistantMessage {
    let mut message = faux_assistant_message_with(
        vec![faux_text("answer")],
        &FauxMessageOptions {
            timestamp: Some(timestamp),
            ..FauxMessageOptions::default()
        },
    );
    requested_model.clone_into(&mut message.model);
    message.response_model = response_model.map(str::to_owned);
    message.usage = usage;
    message
}

fn append_assistant(manager: &mut SessionManager, message: AssistantMessage) -> String {
    manager
        .append(NewEntry::Message(AgentMessage::Assistant(Box::new(
            message,
        ))))
        .expect("assistant entry")
}

fn priced_models(faux: &FauxProvider) -> Arc<ovo_ai::models::Models> {
    let mut model = faux.get_model().clone();
    model.cost.cache_read = 1.0;
    let provider = overlay_models(
        Arc::clone(&faux.provider),
        ModelOverlay::new(vec![AnyModel::Chat(Box::new(model))]),
    );
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(provider);
    models
}

async fn runtime_with_models(
    cwd: &Path,
    models: Arc<ovo_ai::models::Models>,
    session: SessionManager,
    sources: Arc<VectorSources>,
) -> AgentSession {
    let options = AgentSessionOptions::new(
        cwd.to_path_buf(),
        models,
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(super::TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    AgentSession::new(options, session).await.expect("runtime")
}

/// parity: RUNTIME-CACHE-WARM
#[tokio::test(flavor = "current_thread")]
async fn misses_use_served_identity() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");

    manager
        .append(NewEntry::Usage {
            kind: "cache_warm".to_owned(),
            provider: "faux".to_owned(),
            model: "served".to_owned(),
            usage: usage(0, 1_025, 0, 10.0),
            note: None,
        })
        .expect("cache warm entry");

    let counted_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 65_000, usage(1_025, 0, 0, 10.0)),
    );
    let ignored_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 66_000, usage(1_024, 1, 0, 10.0)),
    );
    let switched_id = append_assistant(
        &mut manager,
        assistant(
            "faux-1",
            Some("other-served"),
            67_000,
            usage(1_025, 0, 0, 10.0),
        ),
    );

    manager
        .append(NewEntry::Compaction {
            summary: "compact".to_owned(),
            first_kept_entry_id: None,
            tokens_before: 2_000,
            details: None,
            from_hook: None,
            usage: None,
        })
        .expect("compaction");
    let compaction_baseline_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 68_000, usage(0, 0, 1_025, 10.0)),
    );
    manager
        .append(NewEntry::BranchSummary {
            branch_from_id: Some(compaction_baseline_id.clone()),
            summary: "branch".to_owned(),
            details: None,
            from_hook: None,
            usage: None,
        })
        .expect("branch summary");
    let post_branch_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 69_000, usage(1_025, 0, 0, 10.0)),
    );
    let no_cache_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 70_000, usage(1_025, 0, 0, 10.0)),
    );
    let current_activity_id = append_assistant(
        &mut manager,
        assistant("faux-1", Some("served"), 71_000, usage(0, 0, 1_025, 10.0)),
    );

    append_usage(&mut manager, "cache_warm", usage(0, 0, 2_000, 10.0));
    let measured_read_id = append_assistant(
        &mut manager,
        assistant(
            "faux-1",
            None,
            72_000,
            usage_with_read_rate(1_700, 500, 0, 10.0, 3.0),
        ),
    );
    let uncached_one_id = append_assistant(
        &mut manager,
        assistant("faux-1", None, 73_000, usage(1_700, 0, 0, 10.0)),
    );
    let uncached_two_id = append_assistant(
        &mut manager,
        assistant("faux-1", None, 74_000, usage(1_700, 0, 0, 10.0)),
    );
    let empty_usage_id = append_assistant(
        &mut manager,
        assistant("faux-1", None, 75_000, Usage::default()),
    );
    let after_empty_id = append_assistant(
        &mut manager,
        assistant("faux-1", None, 76_000, usage(1_700, 0, 0, 10.0)),
    );

    let session_file = manager
        .session_file()
        .expect("persisted session")
        .to_path_buf();
    let models = priced_models(&faux);
    let session = runtime_with_models(
        temp.path(),
        Arc::clone(&models),
        manager,
        Arc::clone(&sources),
    )
    .await;
    let waste = session.cache_waste().await.expect("cache waste");

    assert_eq!(waste.missed_tokens, 9_675);
    assert!((waste.missed_cost - 0.084_075).abs() < 0.000_000_000_001);
    assert_eq!(waste.misses.len(), 7);
    assert_total_is_wide_sum(&waste);

    let counted = waste.misses.get(&counted_id).expect("counted miss");
    assert_eq!(counted.missed_tokens, 1_025);
    assert!((counted.missed_cost - 0.009_225).abs() < 0.000_000_000_001);
    assert_eq!(counted.idle_ms, 60_000);
    assert!(!counted.model_changed);

    let switched = waste.misses.get(&switched_id).expect("switched miss");
    assert_eq!(switched.missed_tokens, 1_025);
    assert!((switched.missed_cost - 0.009_225).abs() < 0.000_000_000_001);
    assert_eq!(switched.idle_ms, 1_000);
    assert!(switched.model_changed);

    let current_activity = waste
        .misses
        .get(&current_activity_id)
        .expect("current cache activity miss");
    assert_eq!(current_activity.missed_tokens, 1_025);
    assert!((current_activity.missed_cost - 0.009_225).abs() < 0.000_000_000_001);
    assert_eq!(current_activity.idle_ms, 1_000);
    assert!(!current_activity.model_changed);

    let measured_read = waste
        .misses
        .get(&measured_read_id)
        .expect("measured read miss");
    assert_eq!(measured_read.missed_tokens, 1_500);
    assert!((measured_read.missed_cost - 0.0105).abs() < 0.000_000_000_001);
    assert_eq!(measured_read.idle_ms, 67_000);
    assert!(!measured_read.model_changed);

    for (id, idle_ms) in [
        (&uncached_one_id, 1_000),
        (&uncached_two_id, 1_000),
        (&after_empty_id, 2_000),
    ] {
        let miss = waste.misses.get(id).expect("uncached miss");
        assert_eq!(miss.missed_tokens, 1_700);
        assert!((miss.missed_cost - 0.0153).abs() < 0.000_000_000_001);
        assert_eq!(miss.idle_ms, idle_ms);
        assert!(!miss.model_changed);
    }

    for id in [
        &ignored_id,
        &compaction_baseline_id,
        &post_branch_id,
        &no_cache_id,
        &empty_usage_id,
    ] {
        assert!(!waste.misses.contains_key(id), "{id} must not count");
    }
    session.close().await;
    assert!(matches!(
        session.cache_waste().await,
        Err(CacheWasteError::Write(_))
    ));

    let mut reopened = store
        .open(&session_file, OpenOptions::default())
        .expect("reopened session");
    reopened
        .branch(&compaction_baseline_id)
        .expect("branch to compaction baseline");
    let session = runtime_with_models(temp.path(), models, reopened, sources).await;
    let waste = session.cache_waste().await.expect("reopened cache waste");
    assert_eq!(waste.missed_tokens, 2_050);
    assert!((waste.missed_cost - 0.01845).abs() < 0.000_000_000_001);
    assert_eq!(waste.misses.len(), 2);
    assert_total_is_wide_sum(&waste);
    assert!(waste.misses.contains_key(&counted_id));
    assert!(waste.misses.contains_key(&switched_id));
    assert!(!waste.misses.contains_key(&current_activity_id));
    session.close().await;
}

fn append_usage(manager: &mut SessionManager, kind: &str, usage: Usage) -> String {
    manager
        .append(NewEntry::Usage {
            kind: kind.to_owned(),
            provider: "faux".to_owned(),
            model: "faux-1".to_owned(),
            usage,
            note: None,
        })
        .expect("usage entry")
}

#[tokio::test(flavor = "current_thread")]
async fn reopened_discriminators() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let first = append_usage(&mut manager, "cache_warm", usage(0, 5_000, 0, 10.0));
    append_usage(&mut manager, "cache_warm", usage(0, 100, 0, 10.0));
    append_assistant(
        &mut manager,
        assistant("faux-1", None, 65_000, usage(5_000, 0, 0, 10.0)),
    );
    let path = manager.session_file().expect("session file").to_owned();
    drop(manager);

    let models = priced_models(&provider());
    let scan = async || {
        let reopened = store.open(&path, OpenOptions::default()).expect("reopen");
        let session =
            runtime_with_models(temp.path(), models.clone(), reopened, sources.clone()).await;
        let result = session.cache_waste().await;
        session.close().await;
        result
    };
    assert_eq!(scan().await.expect("clean branch"), CacheWaste::default());
    let clean = fs::read(&path).expect("clean bytes");
    for (needle, occurrence, pointer, field) in [
        ("\"kind\":\"cache_warm\"", 2, "", "kind"),
        ("\"role\":\"assistant\"", 1, "/message", "role"),
    ] {
        for replacement in [
            None,
            Some(Value::Null),
            Some(json!(3)),
            Some(json!(true)),
            Some(json!({})),
            Some(json!([])),
        ] {
            fs::write(&path, &clean).expect("reset session");
            rewrite_session_line(&path, needle, occurrence, |entry| {
                let object = entry
                    .pointer_mut(pointer)
                    .and_then(Value::as_object_mut)
                    .expect("record");
                assert!(object.shift_remove(field).is_some());
                if let Some(value) = &replacement {
                    object.insert(field.to_owned(), value.clone());
                }
            });
            let result = scan().await;
            assert!(
                matches!(result, Err(CacheWasteError::MalformedEntry(_))),
                "{field} = {replacement:?}: {result:?}"
            );
        }
    }

    fs::write(&path, clean).expect("reset session");
    let mut control = store.open(&path, OpenOptions::default()).expect("reopen");
    control.branch(&first).expect("branch from first warm");
    append_usage(&mut control, "other", usage(0, 100, 0, 10.0));
    control
        .append(NewEntry::Message(super::user_message("hello", 6_000)))
        .expect("user");
    let turn = append_assistant(
        &mut control,
        assistant("faux-1", None, 65_000, usage(5_000, 0, 0, 10.0)),
    );
    drop(control);
    let with_unrelated = scan().await.expect("unrelated usage and user message");
    assert_eq!(with_unrelated.missed_tokens, 5_000);
    assert_eq!(with_unrelated.misses.len(), 1);
    assert_eq!(with_unrelated.misses[&turn].missed_tokens, 5_000);
    rewrite_session_line(&path, "\"role\":\"assistant\"", 2, |entry| {
        entry["parentId"] = json!(first);
    });
    assert_eq!(scan().await.expect("directly after warm"), with_unrelated);
}

#[tokio::test(flavor = "current_thread")]
async fn corrupt_cache_warm_timestamp_is_an_error() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");

    for tokens in [5_000, 100] {
        append_usage(&mut manager, "cache_warm", usage(0, tokens, 0, 10.0));
    }
    append_assistant(
        &mut manager,
        assistant("faux-1", None, 65_000, usage(5_000, 0, 0, 10.0)),
    );
    let session_file = manager
        .session_file()
        .expect("persisted session")
        .to_path_buf();
    drop(manager);

    rewrite_session_line(&session_file, "\"kind\":\"cache_warm\"", 2, |value| {
        value
            .as_object_mut()
            .expect("entry object")
            .insert("timestamp".to_owned(), Value::from("not-a-date"));
    });

    let reopened = store
        .open(&session_file, OpenOptions::default())
        .expect("reopened session");
    let session = runtime_with_models(temp.path(), priced_models(&faux), reopened, sources).await;
    let error = session
        .cache_waste()
        .await
        .expect_err("an invalid warm timestamp must not silently reprice the session");
    assert!(
        matches!(
            error,
            CacheWasteError::MalformedEntry(EntryError::MalformedField {
                field: "timestamp",
                ..
            })
        ),
        "{error:?}"
    );
    session.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn corrupt_cache_warm_usage_is_an_error() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");

    append_usage(&mut manager, "cache_warm", usage(0, 5_000, 0, 10.0));
    append_assistant(
        &mut manager,
        assistant("faux-1", None, 65_000, usage(5_000, 0, 0, 10.0)),
    );
    let session_file = manager
        .session_file()
        .expect("persisted session")
        .to_path_buf();
    drop(manager);

    rewrite_session_line(&session_file, "\"kind\":\"cache_warm\"", 1, |value| {
        assert!(
            value
                .as_object_mut()
                .expect("entry object")
                .shift_remove("usage")
                .is_some(),
            "usage removed"
        );
    });

    let reopened = store
        .open(&session_file, OpenOptions::default())
        .expect("reopened session");
    let session = runtime_with_models(temp.path(), priced_models(&faux), reopened, sources).await;
    let error = session
        .cache_waste()
        .await
        .expect_err("corrupt cache-warm usage must not silently drop the baseline");
    assert!(
        matches!(
            error,
            CacheWasteError::MalformedEntry(EntryError::MalformedField { field: "usage", .. })
        ),
        "{error:?}"
    );
    session.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn missing_assistant_usage_is_an_error() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");

    append_usage(&mut manager, "cache_warm", usage(0, 5_000, 0, 10.0));
    append_assistant(
        &mut manager,
        assistant("faux-1", None, 65_000, usage(5_000, 0, 0, 10.0)),
    );
    let session_file = manager
        .session_file()
        .expect("persisted session")
        .to_path_buf();
    drop(manager);

    rewrite_session_line(&session_file, "\"role\":\"assistant\"", 1, |value| {
        let message = value
            .get_mut("message")
            .and_then(Value::as_object_mut)
            .expect("assistant object");
        assert!(message.shift_remove("usage").is_some(), "usage removed");
    });

    let reopened = store
        .open(&session_file, OpenOptions::default())
        .expect("reopened session");
    let session = runtime_with_models(temp.path(), priced_models(&faux), reopened, sources).await;
    let error = session
        .cache_waste()
        .await
        .expect_err("missing assistant usage must not be ignored as zero waste");
    assert!(
        matches!(
            error,
            CacheWasteError::MalformedEntry(EntryError::MalformedField {
                field: "message",
                ..
            })
        ),
        "{error:?}"
    );
    session.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn token_overflow_is_an_error() {
    let models = priced_models(&provider());
    for factor in [460, 470, 922, 923, 1_000] {
        let tokens = factor * 10_u64.pow(16);
        for turns in 1..=4_u32 {
            let temp = tempfile::tempdir().expect("tempdir");
            let sources = sources();
            let store = SessionStore::new(temp.path().join("agent"), sources.clone());
            let mut manager = store
                .create(&temp.path().to_string_lossy(), CreateOptions::default())
                .expect("session");
            let warm = append_usage(&mut manager, "cache_warm", usage(0, 0, tokens, 10.0));
            let mut ids = Vec::new();
            for turn in 0..turns {
                ids.push(append_assistant(
                    &mut manager,
                    assistant(
                        "faux-1",
                        None,
                        65_000 + i64::from(turn),
                        usage(tokens, 0, 0, 10.0),
                    ),
                ));
            }
            let path = manager.session_file().expect("session file").to_owned();
            drop(manager);
            let reopened = store.open(&path, OpenOptions::default()).expect("reopen");
            let stored = |id: &str| {
                reopened
                    .session()
                    .entry(id)
                    .expect("entry")
                    .kind()
                    .expect("typed entry")
            };
            let EntryKind::Usage { usage, .. } = stored(&warm) else {
                panic!("expected usage");
            };
            assert_eq!(
                (usage.input, usage.cache_read, usage.cache_write),
                (0, 0, tokens)
            );
            for id in &ids {
                let EntryKind::Message(AgentMessage::Assistant(message)) = stored(id) else {
                    panic!("expected assistant");
                };
                let usage = message.usage;
                assert_eq!(
                    (usage.input, usage.cache_read, usage.cache_write),
                    (tokens, 0, 0)
                );
            }

            let session = runtime_with_models(temp.path(), models.clone(), reopened, sources).await;
            let result = session.cache_waste().await;
            session.close().await;
            let expected = u128::from(tokens) * u128::from(turns);
            if expected > u128::from(u64::MAX) {
                assert!(
                    matches!(result, Err(CacheWasteError::TokenOverflow)),
                    "{tokens} × {turns}: {result:?}"
                );
            } else {
                let waste = result.unwrap_or_else(|error| panic!("{tokens} × {turns}: {error}"));
                assert_eq!(u128::from(waste.missed_tokens), expected);
                assert_eq!(waste.misses.len(), ids.len());
                for id in ids {
                    assert_eq!(waste.misses[&id].missed_tokens, tokens);
                }
                assert_total_is_wide_sum(&waste);
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn individual_token_overflow_is_an_error() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let wide_usage = usage_with_total(HUGE_TOKENS, 0, HUGE_TOKENS, 10.0, 1.0, 0);

    append_usage(&mut manager, "cache_warm", wide_usage);
    append_assistant(&mut manager, assistant("faux-1", None, 65_000, wide_usage));
    let session_file = manager
        .session_file()
        .expect("persisted session")
        .to_path_buf();
    drop(manager);

    let reopened = store
        .open(&session_file, OpenOptions::default())
        .expect("reopened session");
    let session = runtime_with_models(temp.path(), priced_models(&faux), reopened, sources).await;
    let error = session
        .cache_waste()
        .await
        .expect_err("an individual miss wider than u64 must not saturate silently");
    assert!(matches!(error, CacheWasteError::TokenOverflow), "{error:?}");
    session.close().await;
}
