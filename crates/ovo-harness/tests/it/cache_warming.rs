//! Served-model cache-miss accounting over the current branch.

use std::sync::{Arc, Mutex};

use ovo_agent::AgentMessage;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::provider::{ModelOverlay, overlay_models};
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::AnyModel;
use ovo_ai::types::usage::{Usage, UsageCost};
use ovo_config::SettingsManager;
use ovo_harness::{AgentSession, AgentSessionOptions};
use ovo_session::{CreateOptions, NewEntry, OpenOptions, SessionManager, SessionStore, Sources};
use ovo_testkit::faux::{FauxMessageOptions, FauxProvider, faux_assistant_message_with, faux_text};
use ovo_tools::LocalExecutor;

use super::provider;

struct ClockSources {
    now: Mutex<i64>,
    counter: Mutex<u64>,
}

impl ClockSources {
    fn new(now: i64) -> Self {
        Self {
            now: Mutex::new(now),
            counter: Mutex::new(0),
        }
    }
}

impl Sources for ClockSources {
    fn now_ms(&self) -> i64 {
        *self.now.lock().expect("clock")
    }

    fn random_uuid(&self) -> String {
        let mut counter = self.counter.lock().expect("counter");
        *counter += 1;
        let n = *counter;
        drop(counter);
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        self.random_uuid()
    }
}

fn usage(input: u64, cache_read: u64, cache_write: u64, paid_rate: f64) -> Usage {
    let input_cost = input as f64 * paid_rate / 1_000_000.0;
    let cache_write_cost = cache_write as f64 * paid_rate / 1_000_000.0;
    Usage {
        input,
        output: 1,
        cache_read,
        cache_write,
        total_tokens: input + cache_read + cache_write + 1,
        cost: UsageCost {
            input: input_cost,
            output: 0.0,
            cache_read: cache_read as f64 / 1_000_000.0,
            cache_write: cache_write_cost,
            total: input_cost + cache_write_cost,
            total_from_provider: Some(false),
        },
        cache_write1h: None,
        reasoning: None,
        image_output: None,
    }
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
    cwd: &std::path::Path,
    models: Arc<ovo_ai::models::Models>,
    session: SessionManager,
    sources: Arc<ClockSources>,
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
    let sources = Arc::new(ClockSources::new(5_000));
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

    assert_eq!(waste.missed_tokens, 3_075);
    assert!((waste.missed_cost - 0.027_675).abs() < 0.000_000_000_001);
    assert_eq!(waste.misses.len(), 3);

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

    for id in [
        &ignored_id,
        &compaction_baseline_id,
        &post_branch_id,
        &no_cache_id,
    ] {
        assert!(!waste.misses.contains_key(id), "{id} must not count");
    }
    session.close().await;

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
    assert!(waste.misses.contains_key(&counted_id));
    assert!(waste.misses.contains_key(&switched_id));
    assert!(!waste.misses.contains_key(&current_activity_id));
    session.close().await;
}
