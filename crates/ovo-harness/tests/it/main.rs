// Ported from earendil-works/pi packages/coding-agent/test/suite/agent-session-compaction.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/request-size-overflow.test.ts (MIT).
//! Harness integration tests.

#![expect(
    clippy::panic,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::clone_on_ref_ptr,
    clippy::excessive_nesting,
    clippy::shadow_unrelated,
    clippy::unwrap_in_result,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::needless_pass_by_value,
    clippy::missing_const_for_fn,
    clippy::or_fun_call,
    reason = "integration tests orchestrate fixed-shape scripted providers"
)]
#![expect(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    reason = "the vector replay walks the frozen schema in one scripted pass"
)]
#![expect(
    clippy::print_stdout,
    reason = "the replay prints the per-case byte-check table for the report"
)]

mod bash_vectors;
mod cache_warming;
mod catalog;
mod compaction_properties;
mod compaction_vectors;
mod credentials;
mod extensions;
mod lifecycle_vectors;
mod queue_vectors;
mod reload;
mod resources_trust;
mod resources_vectors;
mod runtime;
mod runtime_interop;
mod session_model;
mod session_vectors;
mod support;
mod tree;
mod tree_vectors;

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_config::SettingsManager;
use ovo_harness::{AgentSession, AgentSessionOptions, SessionEvent};
use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore, SystemSources};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with,
    faux_provider, faux_text,
};
use ovo_tools::LocalExecutor;
pub(crate) use support::{TokioSpawn, provider, system_sources as sources, text_message};

#[tokio::test]
async fn harness_provider_composition_forwards_deferred_requests() {
    let faux = provider();
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let load = ovo_config::ModelsConfig::parse(
        r#"{"providers":{"faux":{"baseUrl":"https://configured.test"}}}"#,
        std::path::Path::new("models.json"),
    );
    assert!(load.error.is_none(), "{:?}", load.error);
    let runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> = Arc::new(catalog::NoCommands);
    let cache = Arc::new(ovo_ai::auth::config_value::CommandCache::default());
    let apis = std::collections::BTreeMap::new();
    let diagnostics =
        ovo_harness::providers::compose_providers(&models, &load, &runner, &cache, &apis);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");

    let model = models
        .get_model("faux", "faux-1")
        .expect("composed faux model");
    faux.set_responses(vec![text_message("deferred through harness composition")]);
    let mut submit = ovo_ai::options::SimpleStreamOptions::default();
    submit.deferred = Some(ovo_ai::options::DeferredRequest::Enabled(true));
    let submitted = models
        .stream_simple(
            &model,
            &ovo_ai::types::context::Context::default(),
            Some(submit),
        )
        .result()
        .await;
    let handle = submitted.deferred.clone().expect("submission handle");
    let fetched = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(
        fetched.stop_reason,
        ovo_ai::types::content::StopReason::Stop
    );
    models
        .cancel_deferred(&model, &handle, None)
        .await
        .expect("cancel through harness composition");
    assert_eq!(
        faux.state.lock().expect("faux state").cancelled_deferred,
        vec![handle]
    );
}

fn models_with(faux: &FauxProvider) -> Arc<ovo_ai::models::Models> {
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    models
}

async fn runtime_for(
    cwd: &std::path::Path,
    faux: &FauxProvider,
    session: SessionManager,
    sources: Arc<dyn ovo_session::Sources>,
) -> AgentSession {
    let options = AgentSessionOptions::new(
        cwd.to_path_buf(),
        models_with(faux),
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    AgentSession::new(options, session).await.expect("runtime")
}

async fn duplicate_history(cwd: &std::path::Path, faux: &FauxProvider) -> AgentSession {
    let sources = sources();
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let mut manager = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed_history(&mut manager);
    let path = manager.session_file().expect("file").to_owned();
    drop(manager);
    let mut file = std::fs::read_to_string(&path).expect("seed");
    let sibling = r#"{"type":"session_info","id":"repeated","parentId":null,"name":"sibling"}"#;
    let start = file.find('\n').expect("header") + 1;
    file.insert_str(start, &format!("{sibling}\n{sibling}\n"));
    std::fs::write(&path, file).expect("duplicate off-branch id");
    let reopened = store.open(&path, OpenOptions::default()).expect("reopen");
    runtime_for(cwd, faux, reopened, sources).await
}

async fn runtime(cwd: &std::path::Path, faux: &FauxProvider) -> AgentSession {
    let sources = sources();
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let session = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    runtime_for(cwd, faux, session, sources).await
}

fn message_json(message: &ovo_agent::AgentMessage) -> serde_json::Value {
    serde_json::to_value(message).expect("message json")
}

fn entry_kind(entry: &serde_json::Map<String, serde_json::Value>) -> String {
    entry
        .get("message")
        .and_then(|message| message.get("role"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| entry.get("type").and_then(serde_json::Value::as_str))
        .expect("entry kind")
        .to_owned()
}

async fn collect(run: &mut ovo_harness::PromptRun) -> Vec<SessionEvent> {
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    events
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_plain_answer_persists_and_settles() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("hello")]);
    let runtime = runtime(temp.path(), &faux).await;
    assert_eq!(runtime.model().expect("model").id, "faux-1");
    let mut run = support::prompt_run(&runtime, "say hello".to_owned(), Vec::new()).await;
    let mut kinds = Vec::new();
    while let Some(event) = run.next().await {
        kinds.push(match event {
            SessionEvent::AgentSettled { .. } => "agent_settled".to_owned(),
            SessionEvent::AgentEnd { .. } => "agent_end".to_owned(),
            SessionEvent::MessageEnd { message } => format!(
                "message_end:{}",
                serde_json::to_value(&message)
                    .expect("message json")
                    .get("role")
                    .and_then(serde_json::Value::as_str)
                    .expect("role")
            ),
            SessionEvent::EntryAppended { entry } => format!(
                "entry:{}",
                entry
                    .get("message")
                    .and_then(|message| message.get("role"))
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| entry.get("type").and_then(serde_json::Value::as_str))
                    .expect("entry kind")
            ),
            _ => "other".to_owned(),
        });
    }
    assert!(kinds.iter().any(|kind| kind == "agent_end"));
    assert_eq!(kinds.last().map(String::as_str), Some("agent_settled"));
    assert!(!kinds.iter().any(|kind| kind.starts_with("entry:")));
    let last = runtime.messages().last().expect("assistant").clone();
    let json = serde_json::to_value(last).expect("json");
    assert_eq!(json["role"], "assistant");
    assert_eq!(json["content"][0]["text"], "hello");
    runtime.close().await;
}

/// A caller that only awaits the outcome never drains the event channel:
/// the run must still settle once the events exceed the channel capacity.
#[tokio::test(flavor = "current_thread")]
async fn outcome_only_caller_does_not_deadlock_a_long_stream() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions {
        token_size: Some(ovo_testkit::faux::FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    })
    .expect("faux provider");
    // One token is four UTF-16 units per chunk, so this answer produces far
    // more message updates than the prompt channel's capacity of 256.
    faux.set_responses(vec![text_message(&"x".repeat(2_000))]);
    let runtime = runtime(temp.path(), &faux).await;
    let run = support::prompt_run(&runtime, "long".to_owned(), Vec::new()).await;
    let outcome = tokio::time::timeout(std::time::Duration::from_secs(10), run.outcome())
        .await
        .expect("outcome resolves without draining the events");
    outcome.expect("run settles");
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_real_tools_complete_multi_turn() {
    use ovo_ai::types::content::StopReason;
    use ovo_testkit::faux::faux_tool_call;
    use serde_json::{Map, Value, json};

    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(temp.path().join("input.txt"), "alpha\n").expect("write input");
    let faux = provider();
    let mut read_args = Map::<String, Value>::new();
    read_args.insert("path".to_owned(), json!("input.txt"));
    let mut edit_args = Map::<String, Value>::new();
    edit_args.insert("path".to_owned(), json!("input.txt"));
    edit_args.insert("oldText".to_owned(), json!("alpha"));
    edit_args.insert("newText".to_owned(), json!("beta"));
    let tool_options = FauxMessageOptions {
        stop_reason: Some(StopReason::ToolUse),
        ..FauxMessageOptions::default()
    };
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_tool_call("read", read_args, Some("read-1"))],
            &tool_options,
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_tool_call("edit", edit_args, Some("edit-1"))],
            &tool_options,
        ))),
        text_message("done"),
    ]);
    let runtime = runtime(temp.path(), &faux).await;
    let mut run =
        support::prompt_run(&runtime, "read then edit input.txt".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::ToolExecutionEnd { tool_name, is_error: false, .. } if tool_name == "read"
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::ToolExecutionEnd { tool_name, is_error: false, .. } if tool_name == "edit"
    )));
    assert!(!events.iter().any(|event| matches!(
        event,
        SessionEvent::EntryAppended { entry } if entry_kind(entry) == "toolResult"
    )));
    assert_eq!(
        std::fs::read_to_string(temp.path().join("input.txt")).expect("read"),
        "beta\n"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn runtime_retries_retryable_error_and_omits_failed_attempt() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let records: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    faux.set_responses(vec![
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("temporary")],
                &FauxMessageOptions {
                    stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                    error_message: Some("provider overloaded".to_owned()),
                    ..FauxMessageOptions::default()
                },
            ),
            &records,
        ),
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("recovered")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
    ]);
    let runtime = runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&runtime, "retry".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::AutoRetryStart {
            attempt: 1,
            delay_ms: 2_000,
            ..
        }
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::AutoRetryEnd {
            success: true,
            attempt: 1,
            ..
        }
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::EntryAppended { entry } if entry.get("type").and_then(serde_json::Value::as_str) == Some("context_edit")
    )));
    {
        let requests = records.lock().expect("records");
        assert_eq!(requests.len(), 2, "initial failed attempt plus retry");
        let retried = serde_json::to_value(&requests[1]).expect("retried request json");
        drop(requests);
        assert!(
            !retried.to_string().contains("temporary"),
            "retried request must omit failed attempt: {retried}"
        );
    }
    let last_agent_end = events.iter().rev().find_map(|event| match event {
        SessionEvent::AgentEnd { messages, .. } => Some(messages),
        _ => None,
    });
    let end_json = serde_json::to_value(last_agent_end.expect("AgentEnd")).expect("end json");
    assert!(end_json.to_string().contains("recovered"));
    assert!(!end_json.to_string().contains("temporary"));
    let assistants = runtime
        .messages()
        .iter()
        .filter(|message| matches!(message, ovo_agent::AgentMessage::Assistant(_)))
        .count();
    assert_eq!(assistants, 1);
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn summary_preserves_options_and_cut() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let captured: Arc<Mutex<Vec<ovo_ai::options::SimpleStreamOptions>>> =
        Arc::new(Mutex::new(Vec::new()));
    let capture_step = |text: &'static str| {
        let captured = Arc::clone(&captured);
        FauxResponseStep::Factory(Box::new(move |_context, options, _state, _model| {
            captured.lock().expect("captured").push(options.clone());
            let message =
                faux_assistant_message_with(vec![faux_text(text)], &FauxMessageOptions::default());
            Box::pin(async move { Ok(message) })
        }))
    };
    faux.set_responses(vec![
        capture_step("history summary"),
        capture_step("turn prefix summary"),
    ]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed_history(&mut session);
    let expected_kept = session
        .session()
        .branch_path(None)
        .last()
        .and_then(|entry| entry.id().map(str::to_owned))
        .expect("last seeded entry");
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(
            serde_json::json!({
                "thinkingBudgets": {"minimal": 111, "medium": 333},
                "compaction": {"keepRecentTokens": 1},
            })
            .as_object()
            .expect("settings object")
            .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    let result = runtime
        .compact(Some("preserve cut".to_owned()))
        .await
        .outcome()
        .await
        .expect("compaction outcome");
    assert_eq!(result.first_kept_entry_id, expected_kept);
    assert!(result.tokens_before > 0);
    assert!(result.estimated_tokens_after.is_some());
    {
        let calls = captured.lock().expect("captured");
        assert!(!calls.is_empty());
        for call in calls.iter() {
            assert_eq!(
                call.thinking_budgets,
                Some(options_thinking_budgets(111, 333))
            );
            assert_eq!(
                call.base.cache_retention,
                Some(ovo_ai::options::CacheRetention::None)
            );
            assert!(call.base.session_id.is_some());
            assert_ne!(
                call.base.session_id.as_deref(),
                Some(runtime.session_id().as_str())
            );
        }
    }
    let already = runtime.compact(None).await.outcome().await;
    assert!(matches!(
        already,
        Err(ovo_harness::CompactError::AlreadyCompacted)
    ));
    runtime.close().await;

    // Exercise threshold_exceeded and check_compaction borrowed branch_path(None) paths.
    let temp2 = tempfile::tempdir().expect("tempdir2");
    let faux2 = provider();
    faux2.set_responses(vec![
        text_message("first"),
        text_message("threshold summary"),
        text_message("threshold prefix"),
        text_message("second"),
    ]);
    let compacting = compacting_runtime(temp2.path(), &faux2).await;
    let mut run =
        support::prompt_run(&compacting, "trigger threshold".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::CompactionEnd {
            reason: ovo_harness::agent_session::events::CompactionReason::Threshold,
            result: Some(_),
            ..
        }
    )));
    run.outcome().await.expect("threshold prompt outcome");
    compacting.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn split_summary_saturated_usage_survives_reopen() {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ai::auth::resolve::ApiKeyAuth;
    use ovo_ai::auth::types::{AuthResult, ModelAuth};
    use ovo_ai::options::StreamOptions;
    use ovo_ai::provider::{ApiDispatch, ChatApi, ProviderAuth, ProviderSpec, create_provider};
    use ovo_ai::stream::{AssistantStream, DoneReason};
    use ovo_ai::transcript::TranscriptContext;
    use ovo_ai::types::message::AssistantMessage;
    use ovo_ai::types::model::{AnyModel, Model};
    use ovo_ai::types::usage::{Usage, UsageCost};

    struct ExactUsageApi {
        responses: Mutex<VecDeque<AssistantMessage>>,
        calls: Arc<AtomicUsize>,
    }

    impl ChatApi for ExactUsageApi {
        fn stream(
            &self,
            _model: &Model,
            _context: TranscriptContext,
            _options: StreamOptions,
        ) -> AssistantStream {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let message = self
                .responses
                .lock()
                .expect("responses")
                .pop_front()
                .expect("queued response");
            let base = message.clone();
            AssistantStream::spawn(base, 4, move |mut sender| async move {
                sender.replace(message).await.ok();
                sender.done(DoneReason::Stop).await.ok();
            })
            .expect("spawn stream")
        }
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let model = faux.get_model().clone();
    let half_usage = Usage {
        input: 10,
        output: 2,
        cache_read: 0,
        cache_write: 0,
        total_tokens: 9_223_372_036_854_775_808,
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
    let half_message = |text: &'static str, usage: Usage| {
        let mut message =
            faux_assistant_message_with(vec![faux_text(text)], &FauxMessageOptions::default());
        message.usage = usage;
        message
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let exact_provider = Arc::new(
        create_provider(ProviderSpec {
            id: model.provider.as_str().to_owned(),
            name: Some("Exact Usage Test".to_owned()),
            base_url: None,
            headers: None,
            auth: ProviderAuth {
                api_key: Some(ApiKeyAuth::custom(
                    "Exact",
                    Arc::new(|_| {
                        Box::pin(async {
                            Ok(Some(AuthResult {
                                auth: ModelAuth::default(),
                                env: None,
                                source: Some("exact".to_owned()),
                            }))
                        })
                    }),
                )),
                oauth: None,
            },
            models: vec![AnyModel::Chat(Box::new(model))],
            api: Some(ApiDispatch::Single(Arc::new(ExactUsageApi {
                responses: Mutex::new(VecDeque::from([
                    half_message("history summary", half_usage),
                    half_message("turn prefix summary", half_usage),
                ])),
                calls: Arc::clone(&calls),
            }))),
            images: BTreeMap::new(),
            classifiers: BTreeMap::new(),
            fetch_models: None,
        })
        .expect("exact provider"),
    );
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(exact_provider);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed_history(&mut session);
    let make_options = || {
        AgentSessionOptions::new(
            temp.path().to_path_buf(),
            Arc::clone(&models),
            SettingsManager::in_memory(
                serde_json::json!({"compaction": {"keepRecentTokens": 1}})
                    .as_object()
                    .expect("settings object")
                    .clone(),
            ),
            Arc::new(LocalExecutor::new()),
            Arc::new(TokioSpawn),
            Arc::clone(&sources),
            temp.path().to_path_buf(),
        )
    };
    let runtime = AgentSession::new(make_options(), session)
        .await
        .expect("runtime");
    let result = runtime
        .compact(None)
        .await
        .outcome()
        .await
        .expect("compaction");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let combined = result.usage.expect("combined usage");
    assert_eq!(combined.total_tokens, u64::MAX);
    assert_eq!(combined.input, 20);
    assert_eq!(combined.output, 4);
    assert!((combined.cost.total - 2.0).abs() < 1e-9);

    let compaction_id = runtime
        .read_session(|manager| {
            let entry = manager
                .session()
                .entries()
                .find(|entry| entry.entry_type() == Some("compaction"))
                .expect("compaction entry");
            let id = entry.id().expect("compaction id").to_owned();
            match entry.kind().expect("compaction kind must decode") {
                ovo_session::EntryKind::Compaction {
                    usage: Some(decoded),
                    ..
                } => {
                    assert_eq!(decoded.total_tokens, u64::MAX);
                    assert_eq!(decoded.input, 20);
                    assert_eq!(decoded.output, 4);
                    assert!((decoded.cost.total - 2.0).abs() < 1e-9);
                }
                other => panic!("unexpected entry kind: {other:?}"),
            }
            id
        })
        .await
        .expect("read compaction");

    let stats = runtime.session_stats().await.expect("stats");
    assert_eq!(stats.tokens.input, 500);
    assert_eq!(stats.tokens.output, 124);
    assert_eq!(stats.tokens.total, 624);
    assert!((stats.cost - 2.0).abs() < 1e-9);

    let path = runtime.session_file().expect("session file");
    runtime.close().await;

    let reopened_manager = store.open(&path, OpenOptions::default()).expect("reopen");
    match reopened_manager
        .session()
        .entry(&compaction_id)
        .expect("reopened entry")
        .kind()
        .expect("reopened compaction kind must decode")
    {
        ovo_session::EntryKind::Compaction {
            usage: Some(decoded),
            ..
        } => {
            assert_eq!(decoded.total_tokens, u64::MAX);
            assert_eq!(decoded.input, 20);
            assert_eq!(decoded.output, 4);
            assert!((decoded.cost.total - 2.0).abs() < 1e-9);
        }
        other => panic!("unexpected reopened entry kind: {other:?}"),
    }
    let reopened = AgentSession::new(make_options(), reopened_manager)
        .await
        .expect("reopened runtime");
    let reopened_stats = reopened.session_stats().await.expect("reopened stats");
    assert_eq!(reopened_stats.tokens.input, 500);
    assert_eq!(reopened_stats.tokens.output, 124);
    assert_eq!(reopened_stats.tokens.total, 624);
    assert!((reopened_stats.cost - 2.0).abs() < 1e-9);
    reopened.close().await;
}

/// A stored assistant whose usage saturated at `u64::MAX` (+ 1 cache-read)
/// must not overflow the exact-projection recovery arithmetic on the writer
/// thread when the session is resumed: the pre-prompt overflow compaction
/// and the following prompt complete and the writer stays usable.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn resumed_saturated_usage_keeps_writer_usable() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("summary"), text_message("answer")]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    session
        .append(ovo_session::NewEntry::Message(user_message(
            "start",
            1_700_000_000_000,
        )))
        .expect("user");
    let mut assistant = faux_assistant_message_with(
        vec![faux_text("done")],
        &FauxMessageOptions {
            timestamp: Some(1_700_000_000_001),
            ..FauxMessageOptions::default()
        },
    );
    assistant.usage.input = u64::MAX;
    assistant.usage.cache_read = 1;
    session
        .append(ovo_session::NewEntry::Message(
            ovo_agent::AgentMessage::Assistant(Box::new(assistant)),
        ))
        .expect("assistant");
    let path = session.session_file().expect("session file").to_owned();
    drop(session);
    let reopened_manager = store.open(&path, OpenOptions::default()).expect("reopen");
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(
            serde_json::json!({"compaction": {"keepRecentTokens": 1}})
                .as_object()
                .expect("settings object")
                .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, reopened_manager)
        .await
        .expect("reopened runtime");

    let mut run = support::prompt_run(&runtime, "next".to_owned(), Vec::new()).await;
    while run.next().await.is_some() {}
    run.outcome().await.expect("resumed prompt outcome");
    let compacted = runtime
        .read_session(|manager| {
            (
                manager
                    .session()
                    .entries()
                    .any(|entry| entry.entry_type() == Some("compaction")),
                manager.session().entries().count(),
            )
        })
        .await
        .expect("writer still usable after resumed prompt");
    assert!(compacted.0, "overflow compaction must fire on resume");
    assert!(compacted.1 > 2, "prompt entries appended: {}", compacted.1);
    let last = runtime.messages().last().expect("final assistant").clone();
    let json = serde_json::to_value(last).expect("json");
    assert_eq!(json["role"], "assistant");
    assert_eq!(json["content"][0]["text"], "answer");
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn plain_and_normalized_delivery() {
    use ovo_ai::types::content::ImageContent;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let records: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = tokio_util::sync::CancellationToken::new();
    let ready = Arc::clone(&entered);
    let resume = release.clone();
    let rec_pause = Arc::clone(&records);
    faux.set_responses(vec![
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("plain reply")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
        FauxResponseStep::Factory(Box::new(move |context, _options, _state, _model| {
            rec_pause
                .lock()
                .expect("records")
                .push(context.messages().to_vec());
            let ready = Arc::clone(&ready);
            let resume = resume.clone();
            Box::pin(async move {
                ready.notify_one();
                resume.cancelled().await;
                Ok(faux_assistant_message_with(
                    vec![faux_text("before follow-up")],
                    &FauxMessageOptions::default(),
                ))
            })
        })),
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("after follow-up")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("final plain")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
    ]);
    let runtime = runtime(temp.path(), &faux).await;

    // 1. Plain prompt (pairs.is_empty() fast path).
    let mut first = support::prompt_run(&runtime, "hello plain".to_owned(), Vec::new()).await;
    let first_events = collect(&mut first).await;
    first.outcome().await.expect("first outcome");
    assert!(first_events.iter().any(|event| matches!(
        event,
        SessionEvent::AgentEnd { messages, will_retry: false }
            if serde_json::to_value(messages).expect("json").to_string().contains("hello plain")
                && serde_json::to_value(messages).expect("json").to_string().contains("plain reply")
    )));

    // 2. Normalized follow-up delivery (unsupported bmp image rewritten to hint).
    let mut second = support::prompt_run(&runtime, "start paused".to_owned(), Vec::new()).await;
    let waiter = entered.notified();
    tokio::pin!(waiter);
    let mut reached = false;
    for _ in 0..4096 {
        if reached {
            break;
        }
        tokio::select! {
            biased;
            () = &mut waiter => reached = true,
            event = second.next() => {
                assert!(event.is_some(), "event stream ended before the provider was reached");
            }
        }
    }
    assert!(reached, "provider never reached within the event budget");
    assert!(matches!(
        runtime
            .follow_up(
                "queued bmp".to_owned(),
                vec![ImageContent {
                    data: "AAAA".to_owned(),
                    mime_type: "image/bmp".to_owned(),
                }],
                ovo_harness::InputSource::Interactive,
            )
            .await,
        Ok(ovo_harness::QueueOutcome::Queued {
            expansion_error: None
        })
    ));
    release.cancel();
    let second_events = collect(&mut second).await;
    second.outcome().await.expect("second outcome");
    let third_request = {
        let calls = records.lock().expect("records");
        assert_eq!(calls.len(), 3);
        serde_json::to_value(&calls[2])
            .expect("third request json")
            .to_string()
    };
    assert!(
        third_request.contains(
            "[Image omitted: could not be converted to a supported inline image format.]"
        ),
        "normalized follow-up hint missing from request: {third_request}"
    );
    assert!(
        !third_request.contains("image/bmp"),
        "raw unsupported image leaked into request: {third_request}"
    );
    let second_end = second_events
        .iter()
        .rev()
        .find_map(|event| match event {
            SessionEvent::AgentEnd { messages, .. } => Some(
                serde_json::to_value(messages)
                    .expect("end json")
                    .to_string(),
            ),
            _ => None,
        })
        .expect("second AgentEnd");
    assert!(
        second_end.contains(
            "[Image omitted: could not be converted to a supported inline image format.]"
        )
    );
    assert!(!second_end.contains("image/bmp"));

    // 3. Subsequent plain prompt confirms normalized_messages cleared.
    let mut third = support::prompt_run(&runtime, "plain again".to_owned(), Vec::new()).await;
    let third_events = collect(&mut third).await;
    third.outcome().await.expect("third outcome");
    assert!(third_events.iter().any(|event| matches!(
        event,
        SessionEvent::AgentEnd { messages, will_retry: false }
            if serde_json::to_value(messages).expect("json").to_string().contains("final plain")
    )));
    runtime.close().await;
}

#[tokio::test(start_paused = true)]
async fn dropped_name_waiter_cannot_hide_poison() {
    use futures::FutureExt;
    use ovo_harness::{CompactError, NavigateTreeError, PromptError, WriteError};

    let scenario = session_model::Scenario::new().await;
    let session = &scenario.session;
    let before = support::entries_from(session, 0).await;
    session_model::block_append(&session.session_file().expect("file")).await;
    let release = session_model::hold_writer(session).await;
    assert!(session.set_session_name("lost").now_or_never().is_none());
    release.send(()).expect("release");
    assert_eq!(support::entries_from(session, 0).await, before);
    let Err(PromptError::Persist(WriteError::Append(first))) =
        support::prompt_started(session, "next".into(), vec![]).await
    else {
        panic!("poison must reject prompt admission")
    };
    let Err(CompactError::Persist(WriteError::Append(manual))) =
        session.compact(None).await.outcome().await
    else {
        panic!("poison must reject manual compaction")
    };
    assert!(Arc::ptr_eq(&first, &manual));
    let target = before[0]["id"].as_str().expect("target");
    for summarize in [false, true] {
        let mut options = ovo_harness::NavigateTreeOptions::default();
        options.summarize = summarize;
        let Err(NavigateTreeError::Persist(WriteError::Append(tree))) =
            session.navigate_tree(target, options).await.outcome().await
        else {
            panic!("poison must reject navigation")
        };
        assert!(Arc::ptr_eq(&first, &tree));
    }
    assert_eq!(scenario.calls(), 0);
    assert_eq!(support::entries_from(session, 0).await, before);
    session.close().await;
}

async fn failed_recovery_edit(error: &str) -> Vec<SessionEvent> {
    let scenario = session_model::Scenario::new().await;
    let session = &scenario.session;
    scenario.faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(error_message(error))),
        text_message("unreachable summary"),
        text_message("unreachable prefix"),
    ]);
    let (mut run, post_run) = scenario.held().await;
    session_model::block_append(&session.session_file().expect("file")).await;
    let start = tokio::time::Instant::now();
    post_run.release();
    let events = collect(&mut run).await;
    assert!(
        matches!(
            run.outcome().await,
            Err(ovo_harness::PromptError::Persist(
                ovo_harness::WriteError::Append(_)
            ))
        ),
        "failed omission must fail the prompt"
    );
    assert_eq!(scenario.calls(), 1, "no summary or retry");
    assert!(
        start.elapsed() < std::time::Duration::from_millis(2000),
        "slept through backoff"
    );
    assert!(!session.abort_retry(), "retry handle still active");
    assert!(
        !events.iter().any(|event| matches!(
            event,
            SessionEvent::EntryAppended { .. } | SessionEvent::CompactionStart { .. }
        )),
        "uncommitted edit must not be published or summarized"
    );
    session.close().await;
    events
}

#[tokio::test(start_paused = true)]
async fn failed_retry_edit_ends_without_backoff() {
    let events = failed_recovery_edit("provider overloaded").await;
    let retries: Vec<_> = events
        .iter()
        .filter(|event| {
            matches!(
                event,
                SessionEvent::AutoRetryStart { .. }
                    | SessionEvent::AutoRetryEnd { .. }
                    | SessionEvent::AgentSettled { .. }
            )
        })
        .collect();
    assert!(matches!(&retries[..], [
        SessionEvent::AutoRetryStart { attempt: 1, .. },
        SessionEvent::AutoRetryEnd { success: false, attempt: 1, final_error: Some(reason) },
        SessionEvent::AgentSettled { .. }
    ] if reason == "session persistence failed"));
}

#[tokio::test(start_paused = true)]
async fn failed_overflow_edit_never_summarizes() {
    failed_recovery_edit("prompt is too long").await;
}

#[tokio::test(start_paused = true)]
async fn recovery_emits_only_new_edits() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(error_message("provider overloaded"))),
        text_message("recovered"),
    ]);
    let session = duplicate_history(temp.path(), &faux).await;
    let mut run = support::prompt_run(&session, "retry".into(), vec![]).await;
    let emitted: Vec<_> = collect(&mut run)
        .await
        .into_iter()
        .filter_map(|event| match event {
            SessionEvent::EntryAppended { entry } => Some(serde_json::Value::Object(entry)),
            _ => None,
        })
        .collect();
    run.outcome().await.expect("retry");
    let edits: Vec<_> = support::entries_from(&session, 0)
        .await
        .into_iter()
        .filter(|entry| entry["type"] == "context_edit")
        .collect();
    assert_eq!(edits.len(), 1);
    assert_eq!(emitted, edits);
    session.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_resume_does_not_duplicate_model_or_system_entries() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("first"), text_message("second")]);
    let first_sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&first_sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let first = runtime_for(temp.path(), &faux, session, first_sources).await;
    let file = first.session_file().expect("session file");
    let mut run = support::prompt_run(&first, "one".to_owned(), Vec::new()).await;
    collect(&mut run).await;
    first.close().await;

    let second_sources = sources();
    let reopened_store = SessionStore::new(temp.path().join("agent"), Arc::clone(&second_sources));
    let reopened = reopened_store
        .open(&file, OpenOptions::default())
        .expect("reopen");
    let second = runtime_for(temp.path(), &faux, reopened, second_sources).await;
    assert!(second.model_fallback_message().is_none());
    let mut run = support::prompt_run(&second, "two".to_owned(), Vec::new()).await;
    collect(&mut run).await;
    second.close().await;

    let text = std::fs::read_to_string(file).expect("session jsonl");
    let rows = text
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("json"))
        .collect::<Vec<_>>();
    let model_changes = rows
        .iter()
        .filter(|row| row.get("type").and_then(serde_json::Value::as_str) == Some("model_change"))
        .count();
    let system_messages = rows
        .iter()
        .filter(|row| {
            row.pointer("/message/role")
                .and_then(serde_json::Value::as_str)
                == Some("system")
        })
        .count();
    assert_eq!(model_changes, 1);
    assert_eq!(system_messages, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_abort_mid_tool_settles_aborted() {
    use ovo_ai::types::content::StopReason;
    use ovo_testkit::faux::faux_tool_call;
    use serde_json::{Map, Value, json};

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let mut args = Map::<String, Value>::new();
    args.insert("command".to_owned(), json!("sleep 60"));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_tool_call("bash", args, Some("bash-1"))],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let runtime = Arc::new(runtime(temp.path(), &faux).await);
    let mut run = support::prompt_run(&runtime, "run sleep".to_owned(), Vec::new()).await;
    let mut abort = None;
    let mut settled_aborted = false;
    while let Some(event) = run.next().await {
        if matches!(event, SessionEvent::ToolExecutionStart { .. }) && abort.is_none() {
            let aborting = Arc::clone(&runtime);
            abort = Some(tokio::spawn(async move { aborting.abort().await }));
        }
        if matches!(event, SessionEvent::AgentSettled { aborted: true }) {
            settled_aborted = true;
            break;
        }
    }
    assert!(
        settled_aborted,
        "the run settles with an explicit AgentSettled {{ aborted: true }}"
    );
    abort.expect("abort task").await.expect("abort task");
    run.outcome().await.expect("aborted run outcome");
    let last = runtime.messages().last().map(message_json);
    assert!(last.is_some());
    let lines = session_lines(temp.path());
    let tool_result = lines
        .iter()
        .find(|line| line.pointer("/message/role").and_then(Value::as_str) == Some("toolResult"))
        .expect("persisted toolResult");
    assert_eq!(
        tool_result.pointer("/message/toolCallId"),
        Some(&json!("bash-1")),
        "the aborted tool result carries the tool call's id"
    );
    let aborted_assistant = lines
        .iter()
        .rev()
        .find(|line| line.pointer("/message/role").and_then(Value::as_str) == Some("assistant"))
        .expect("persisted assistant");
    assert_eq!(
        aborted_assistant.pointer("/message/stopReason"),
        Some(&json!("aborted")),
        "the persisted assistant message is aborted"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn two_concurrent_aborts_both_return() {
    use ovo_ai::types::content::StopReason;
    use ovo_testkit::faux::faux_tool_call;
    use serde_json::{Map, Value, json};

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let mut args = Map::<String, Value>::new();
    args.insert("command".to_owned(), json!("sleep 60"));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_tool_call("bash", args, Some("bash-1"))],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let runtime = Arc::new(runtime(temp.path(), &faux).await);
    let mut run = support::prompt_run(&runtime, "run sleep".to_owned(), Vec::new()).await;
    let mut tool_started = false;
    while let Some(event) = run.next().await {
        if matches!(event, SessionEvent::ToolExecutionStart { .. }) {
            tool_started = true;
            break;
        }
    }
    assert!(tool_started, "tool started before abort");

    let rt1 = Arc::clone(&runtime);
    let rt2 = Arc::clone(&runtime);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let a1 = tokio::spawn(async move { rt1.abort().await });
        let a2 = tokio::spawn(async move { rt2.abort().await });
        a1.await.expect("abort1 task");
        a2.await.expect("abort2 task");
    })
    .await
    .expect("both aborts returned within 5s");
    runtime.close().await;
}

fn session_lines(root: &std::path::Path) -> Vec<serde_json::Value> {
    let mut files = Vec::new();
    let mut stack = vec![root.join("agent")];
    while let Some(dir) = stack.pop() {
        if let Ok(read) = std::fs::read_dir(&dir) {
            for entry in read.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "jsonl") {
                    files.push(path);
                }
            }
        }
    }
    assert_eq!(files.len(), 1, "exactly one session file");
    std::fs::read_to_string(&files[0])
        .expect("session file")
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("line json"))
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn prompt_while_active_is_already_running() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    // The first response pends long enough that the run is still active when
    // the second prompt arrives.
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        |_context, _options, _state, _model| {
            Box::pin(async {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                Ok(faux_assistant_message_with(
                    vec![faux_text("late")],
                    &FauxMessageOptions::default(),
                ))
            })
        },
    ))]);
    let runtime = runtime(temp.path(), &faux).await;
    let _run = runtime
        .prompt("first".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("first prompt starts");
    // Yield so the spawned run marks itself active before the second prompt.
    tokio::task::yield_now().await;
    let error = runtime
        .prompt("second".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect_err("second prompt is rejected");
    assert_eq!(
        error.to_string(),
        "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message."
    );
    runtime.abort().await;
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn prompt_without_any_model_is_no_model() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    // An empty registry: no provider registered, no model anywhere.
    let empty_models = create_models(CreateModelsOptions::default());
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        empty_models,
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    assert!(runtime.model().is_none());
    let fallback = runtime.model_fallback_message().expect("fallback message");
    assert!(
        fallback.starts_with("No models available."),
        "fallback: {fallback}"
    );
    let error = runtime
        .prompt("hi".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect_err("no model selected");
    assert!(
        error.to_string().starts_with("No model selected."),
        "error: {error}"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn compact_without_any_model_is_no_model() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let empty_models = create_models(CreateModelsOptions::default());
    let package_dir = temp.path().to_path_buf();
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        empty_models,
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        package_dir.clone(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");

    // Ports agent-session-compaction.test.ts L274-L280.
    let mut compaction = runtime.compact(None).await;
    let events = collect_compaction(&mut compaction).await;
    let no_model = ovo_harness::model::format_no_model_selected_message(&package_dir);
    let compaction_error = format!("Compaction failed: {no_model}");
    assert_eq!(events.len(), 2, "events: {events:?}");
    assert!(matches!(
        events.first(),
        Some(SessionEvent::CompactionStart {
            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
        })
    ));
    assert!(matches!(
        events.get(1),
        Some(SessionEvent::CompactionEnd {
            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
            result: None,
            aborted: false,
            will_retry: false,
            error_message: Some(message),
        }) if message == &compaction_error
    ));

    let outcome = compaction.outcome().await;
    assert!(matches!(
        outcome,
        Err(ovo_harness::CompactError::NoModel { .. })
    ));
    assert_eq!(
        outcome.expect_err("no model compaction").to_string(),
        no_model
    );
    runtime.close().await;
}

fn overloaded() -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(faux_assistant_message_with(
        Vec::new(),
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Error),
            error_message: Some("529 overloaded_error: Overloaded".to_owned()),
            ..FauxMessageOptions::default()
        },
    )))
}

#[tokio::test(start_paused = true)]
async fn abort_inside_retried_request_is_not_success() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![
        overloaded(),
        waiting_step(
            faux_assistant_message_with(Vec::new(), &FauxMessageOptions::default()),
            entered.clone(),
        ),
    ]);
    let session = runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&session, "retry".into(), Vec::new()).await;
    entered.notified().await;
    session.abort().await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(event,
        SessionEvent::MessageEnd { message: ovo_agent::AgentMessage::Assistant(answer) }
            if answer.stop_reason == ovo_ai::types::content::StopReason::Aborted
    )));
    let terminal: Vec<_> = events
        .into_iter()
        .filter(|event| {
            matches!(
                event,
                SessionEvent::AutoRetryEnd { .. } | SessionEvent::AgentSettled { .. }
            )
        })
        .collect();
    assert_eq!(
        terminal,
        [
            SessionEvent::AutoRetryEnd {
                success: false,
                attempt: 1,
                final_error: Some("Retry cancelled".into()),
            },
            SessionEvent::AgentSettled { aborted: true },
        ]
    );
    session.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn abort_during_retry_backoff_cancels_the_retry() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![overloaded(), text_message("retried")]);
    let runtime = runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&runtime, "try".to_owned(), Vec::new()).await;

    // Drive events; abort the moment the backoff starts.
    let mut events: Vec<SessionEvent> = Vec::new();
    let mut abort_at = None;
    while let Some(event) = run.next().await {
        if matches!(event, SessionEvent::AutoRetryStart { .. }) && abort_at.is_none() {
            abort_at = Some(std::time::Instant::now());
            runtime.abort().await;
        }
        events.push(event);
    }
    let elapsed = abort_at.expect("retry started").elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "run ended {elapsed:?} after the abort, the backoff slept out"
    );

    let retry_end = events.iter().find_map(|event| match event {
        SessionEvent::AutoRetryEnd {
            success,
            attempt,
            final_error,
        } => Some((*success, *attempt, final_error.clone())),
        _ => None,
    });
    assert_eq!(
        retry_end,
        Some((false, 1, Some("Retry cancelled".to_owned()))),
        "events: {events:?}"
    );
    let settled = events.iter().find_map(|event| match event {
        SessionEvent::AgentSettled { aborted } => Some(*aborted),
        _ => None,
    });
    assert_eq!(settled, Some(true), "events: {events:?}");
    // AutoRetryEnd comes before AgentSettled.
    let end_index = events
        .iter()
        .position(|event| matches!(event, SessionEvent::AutoRetryEnd { .. }));
    let settled_index = events
        .iter()
        .position(|event| matches!(event, SessionEvent::AgentSettled { .. }));
    assert!(end_index < settled_index, "order: {events:?}");

    assert_eq!(
        faux.state.lock().expect("state").call_count,
        1,
        "exactly one provider request"
    );

    let lines = session_lines(temp.path());
    assert!(
        lines
            .iter()
            .any(|line| line["type"].as_str() == Some("context_edit")),
        "the failed attempt's context_edit is persisted"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn tools_allow_selects_exact_tools_and_prompt_rules() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("done")]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let mut options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    options.tools = ovo_harness::tools::ToolsOption::Allow(vec![
        "read".to_owned(),
        "grep".to_owned(),
        "ls".to_owned(),
    ]);
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    assert_eq!(runtime.active_tool_names(), vec!["read", "grep", "ls"]);

    let mut run = support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;
    drop(collect(&mut run).await);

    let lines = session_lines(temp.path());
    let system = lines
        .iter()
        .find(|line| {
            line["type"].as_str() == Some("message")
                && line["message"]["role"].as_str() == Some("system")
        })
        .expect("system message");
    let tools_section = system["message"]["sections"]["tools"]
        .as_str()
        .expect("tools section");
    for name in ["read", "grep", "ls"] {
        assert!(
            tools_section.contains(&format!("- {name}:")),
            "tools section lists {name}: {tools_section}"
        );
    }
    for name in ["bash", "edit", "write", "find", "powershell"] {
        assert!(
            !tools_section.contains(&format!("- {name}:")),
            "tools section omits {name}: {tools_section}"
        );
    }
    let rules = system["message"]["sections"]["rules"]
        .as_str()
        .unwrap_or_default();
    // grep and ls are present, so the bash-for-file-operations rule is absent.
    assert!(
        !rules.contains("for file operations"),
        "no bash file-operations rule: {rules}"
    );
    runtime.close().await;
}

/// `thinkingBudgets`/`httpIdleTimeoutMs` reach the stream options the
/// provider sees (sdk.ts L342-L346/L436): the factory step captures the
/// exact `SimpleStreamOptions` of the request.
#[tokio::test(flavor = "current_thread")]
async fn stream_options_carry_thinking_budgets_and_idle_timeout() {
    use std::sync::Mutex;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let captured: Arc<Mutex<Option<ovo_ai::options::SimpleStreamOptions>>> =
        Arc::new(Mutex::new(None));
    let capture = Arc::clone(&captured);
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        move |_context, options, _state, _model| {
            *capture.lock().expect("capture") = Some(options.clone());
            Box::pin(async {
                Ok(faux_assistant_message_with(
                    vec![faux_text("ok")],
                    &FauxMessageOptions::default(),
                ))
            })
        },
    ))]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(
            serde_json::json!({
                "thinkingBudgets": {"minimal": 111, "medium": 333},
                "httpIdleTimeoutMs": 42_000,
            })
            .as_object()
            .expect("map")
            .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    let mut run = support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;
    drop(collect(&mut run).await);
    let seen = captured.lock().expect("captured").clone().expect("request");
    assert_eq!(
        seen.thinking_budgets,
        Some(options_thinking_budgets(111, 333))
    );
    // No provider-retry timeout: the idle timeout is the fallback.
    assert_eq!(seen.base.timeout_ms, Some(42_000));
    runtime.close().await;
}

const fn options_thinking_budgets(
    minimal: u64,
    medium: u64,
) -> ovo_ai::simple_options::ThinkingBudgets {
    ovo_ai::simple_options::ThinkingBudgets {
        minimal: Some(minimal),
        low: None,
        medium: Some(medium),
        high: None,
    }
}

/// Per captured request: the timeout and the provider retry count.
type CapturedRequestOptions = Arc<Mutex<Vec<(Option<u64>, Option<u32>)>>>;

/// The provider-retry timeout wins over the idle timeout, `maxRetries`
/// reaches the stream options (sdk.ts L349), and an idle
/// timeout of `0` falls back to upstream's 2147483647 ms ceiling
/// (sdk.ts L342-L346).
#[tokio::test(flavor = "current_thread")]
async fn stream_options_timeout_precedence_and_zero_ceiling() {
    use std::sync::Mutex;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let captured: CapturedRequestOptions = Arc::new(Mutex::new(Vec::new()));
    let capture = Arc::clone(&captured);
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        move |_context, options, _state, _model| {
            capture
                .lock()
                .expect("capture")
                .push((options.base.timeout_ms, options.base.max_retries));
            Box::pin(async {
                Ok(faux_assistant_message_with(
                    vec![faux_text("ok")],
                    &FauxMessageOptions::default(),
                ))
            })
        },
    ))]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(
            serde_json::json!({
                "retry": {"provider": {"timeoutMs": 5_000, "maxRetries": 2}},
                "httpIdleTimeoutMs": 0,
            })
            .as_object()
            .expect("map")
            .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    let mut run = support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;
    drop(collect(&mut run).await);
    let timeouts = captured.lock().expect("captured").clone();
    assert_eq!(
        timeouts,
        vec![(Some(5_000), Some(2))],
        "timeouts: {timeouts:?}"
    );
    runtime.close().await;

    // Zero idle without a provider-retry timeout: the ceiling applies.
    let temp2 = tempfile::tempdir().expect("tempdir");
    let faux2 = provider();
    let captured2: Arc<Mutex<Vec<Option<u64>>>> = Arc::new(Mutex::new(Vec::new()));
    let capture2 = Arc::clone(&captured2);
    faux2.set_responses(vec![FauxResponseStep::Factory(Box::new(
        move |_context, options, _state, _model| {
            capture2
                .lock()
                .expect("capture")
                .push(options.base.timeout_ms);
            Box::pin(async {
                Ok(faux_assistant_message_with(
                    vec![faux_text("ok")],
                    &FauxMessageOptions::default(),
                ))
            })
        },
    ))]);
    let sources2: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
    let store2 = SessionStore::new(temp2.path().join("agent"), Arc::clone(&sources2));
    let session2 = store2
        .create(&temp2.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options2 = AgentSessionOptions::new(
        temp2.path().to_path_buf(),
        models_with(&faux2),
        SettingsManager::in_memory(
            serde_json::json!({"httpIdleTimeoutMs": 0})
                .as_object()
                .expect("map")
                .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources2,
        temp2.path().to_path_buf(),
    );
    let runtime2 = AgentSession::new(options2, session2)
        .await
        .expect("runtime");
    let mut run2 = support::prompt_run(&runtime2, "hi".to_owned(), Vec::new()).await;
    drop(collect(&mut run2).await);
    let timeouts2 = captured2.lock().expect("captured").clone();
    assert_eq!(
        timeouts2,
        vec![Some(2_147_483_647)],
        "timeouts: {timeouts2:?}"
    );
    runtime2.close().await;
}

/// `steeringMode`/`followUpMode`/`images.autoResize` reach the agent and
/// tool-context construction: a runtime configured with non-default values
/// prompts end to end (the print-mode surface never queues, so the modes
/// only construction-wire here).
#[tokio::test(flavor = "current_thread")]
async fn queue_modes_and_auto_resize_construct_end_to_end() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("done")]);
    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let options = AgentSessionOptions::new(
        temp.path().to_path_buf(),
        models_with(&faux),
        SettingsManager::in_memory(
            serde_json::json!({
                "steeringMode": "all",
                "followUpMode": "all",
                "images": {"autoResize": false},
            })
            .as_object()
            .expect("map")
            .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = AgentSession::new(options, session).await.expect("runtime");
    assert_eq!(runtime.steering_mode(), ovo_agent::QueueMode::All);
    assert_eq!(runtime.follow_up_mode(), ovo_agent::QueueMode::All);
    runtime
        .set_steering_mode(ovo_agent::QueueMode::OneAtATime)
        .expect("save steering mode");
    runtime
        .set_follow_up_mode(ovo_agent::QueueMode::OneAtATime)
        .expect("save follow-up mode");
    assert_eq!(runtime.steering_mode(), ovo_agent::QueueMode::OneAtATime);
    assert_eq!(runtime.follow_up_mode(), ovo_agent::QueueMode::OneAtATime);
    let mut run = support::prompt_run(&runtime, "hi".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: false })),
        "events: {events:?}"
    );
}

type RecordedContexts = Arc<Mutex<Vec<Vec<ovo_ai::types::message::Message>>>>;

fn recording_step(
    message: ovo_ai::types::message::AssistantMessage,
    records: &RecordedContexts,
) -> FauxResponseStep {
    let records = Arc::clone(records);
    FauxResponseStep::Factory(Box::new(
        move |context: &ovo_ai::transcript::TranscriptContext,
              _options: &ovo_ai::options::SimpleStreamOptions,
              _state: &ovo_testkit::faux::FauxState,
              _model: &ovo_ai::types::model::Model| {
            records
                .lock()
                .expect("records")
                .push(context.messages().to_vec());
            let message = message.clone();
            Box::pin(async move { Ok(message) })
        },
    ))
}

fn waiting_step(
    message: ovo_ai::types::message::AssistantMessage,
    entered: Arc<tokio::sync::Notify>,
) -> FauxResponseStep {
    FauxResponseStep::Factory(Box::new(
        move |_context: &ovo_ai::transcript::TranscriptContext,
              options: &ovo_ai::options::SimpleStreamOptions,
              _state: &ovo_testkit::faux::FauxState,
              _model: &ovo_ai::types::model::Model| {
            let message = message.clone();
            let entered = Arc::clone(&entered);
            let signal = options.base.signal.clone();
            Box::pin(async move {
                entered.notify_one();
                if let Some(signal) = signal {
                    signal.cancelled().await;
                } else {
                    futures::future::pending::<()>().await;
                }
                Ok(message)
            })
        },
    ))
}

fn user_message(text: &str, timestamp: i64) -> ovo_agent::AgentMessage {
    ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
        content: ovo_ai::types::content::TextOrBlocksWithImages::Blocks(vec![
            ovo_ai::types::content::UserContentBlock::Text(ovo_ai::types::content::TextContent {
                text: text.to_owned(),
                text_signature: None,
            }),
        ]),
        timestamp,
    })
}

fn assistant_message(text: &str, timestamp: i64) -> ovo_agent::AgentMessage {
    let mut assistant = faux_assistant_message_with(
        vec![faux_text(text)],
        &FauxMessageOptions {
            timestamp: Some(timestamp),
            ..FauxMessageOptions::default()
        },
    );
    assistant.usage.input = 120;
    assistant.usage.output = 30;
    assistant.usage.total_tokens = 150;
    ovo_agent::AgentMessage::Assistant(Box::new(assistant))
}

fn error_message(error: &str) -> ovo_ai::types::message::AssistantMessage {
    faux_assistant_message_with(
        vec![faux_text("")],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Error),
            error_message: Some(error.to_owned()),
            ..FauxMessageOptions::default()
        },
    )
}

fn length_message(text: &str) -> ovo_ai::types::message::AssistantMessage {
    faux_assistant_message_with(
        vec![faux_text(text)],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Length),
            ..FauxMessageOptions::default()
        },
    )
}

fn seed_history(session: &mut SessionManager) {
    for index in 0..4 {
        let at = 1_700_000_000_000 + index * 20;
        session
            .append(ovo_session::NewEntry::Message(user_message(
                &format!("seed user {index} {}", "x".repeat(160)),
                at,
            )))
            .expect("seed user");
        session
            .append(ovo_session::NewEntry::Message(assistant_message(
                &format!("seed assistant {index} {}", "y".repeat(160)),
                at + 1,
            )))
            .expect("seed assistant");
    }
}

async fn compacting_runtime(cwd: &std::path::Path, faux: &FauxProvider) -> AgentSession {
    let sources = sources();
    let store = SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&cwd.to_string_lossy(), CreateOptions::default())
        .expect("session");
    seed_history(&mut session);
    let options = AgentSessionOptions::new(
        cwd.to_path_buf(),
        models_with(faux),
        SettingsManager::in_memory(
            serde_json::json!({"compaction": {"reserveTokens": 127_000, "keepRecentTokens": 1}})
                .as_object()
                .expect("settings object")
                .clone(),
        ),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    AgentSession::new(options, session).await.expect("runtime")
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn threshold_compaction_then_next_request_carries_summary() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let records: RecordedContexts = Arc::new(Mutex::new(Vec::new()));
    faux.set_responses(vec![
        recording_step(
            faux_assistant_message_with(vec![faux_text("first")], &FauxMessageOptions::default()),
            &records,
        ),
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("compact summary")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
        recording_step(
            faux_assistant_message_with(
                vec![faux_text("turn prefix summary")],
                &FauxMessageOptions::default(),
            ),
            &records,
        ),
        recording_step(
            faux_assistant_message_with(vec![faux_text("second")], &FauxMessageOptions::default()),
            &records,
        ),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut first = support::prompt_run(&runtime, "new question".to_owned(), Vec::new()).await;
    let events = collect(&mut first).await;
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Threshold,
                result: Some(_),
                aborted: false,
                ..
            }
        )),
        "events missing successful threshold compaction: {events:?}"
    );

    let mut second = support::prompt_run(&runtime, "next question".to_owned(), Vec::new()).await;
    drop(collect(&mut second).await);
    {
        let requests = records.lock().expect("records");
        assert!(
            requests.len() >= 3,
            "expected initial, summarization, and next requests"
        );
        let next_json =
            serde_json::to_value(requests.last().expect("next request")).expect("request json");
        drop(requests);
        assert!(
            next_json.to_string().contains(
                "The conversation history before this point was compacted into the following summary:"
            ),
            "next request must carry the compacted summary: {next_json}"
        );
    }
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn overflow_recovery_compacts_and_retries_once() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(error_message("prompt is too long"))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("overflow summary")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("overflow turn prefix")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("recovered")],
            &FauxMessageOptions::default(),
        ))),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&runtime, "overflow please".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(event, SessionEvent::EntryAppended { entry } if entry.get("type").and_then(serde_json::Value::as_str) == Some("context_edit"))));
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Overflow,
                result: Some(_),
                will_retry: true,
                ..
            }
        )),
        "events missing overflow compaction retry: {events:?}"
    );
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::MessageEnd { message: ovo_agent::AgentMessage::Assistant(assistant) }
            if assistant.content.iter().any(|block| matches!(block, ovo_ai::types::content::AssistantContentBlock::Text(text) if text.text == "recovered"))
    )));
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn overflow_recovery_exhausted_has_exact_message() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(error_message("prompt is too long"))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("overflow summary")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("overflow turn prefix")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new({
            let mut message = error_message("prompt is too long");
            message.timestamp = i64::MAX / 2;
            message
        })),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&runtime, "overflow please".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::CompactionEnd { error_message: Some(message), .. }
            if message == "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model."
    )), "missing exact exhaustion event: {events:?}");
    runtime.close().await;
}

// Port of upstream test/suite/regressions/request-size-overflow.test.ts.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn request_size_overflow_compacts_images_and_retries() {
    use ovo_ai::types::content::{ImageContent, UserContentBlock};
    use ovo_ai::types::message::ToolResultMessage;
    use ovo_testkit::faux::{FauxModelDefinition, faux_tool_call};

    const COPILOT_413: &str =
        "github-copilot API error (413): {\"message\":\"failed to parse request\",\"code\":\"\"}";

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions {
        provider: Some("github-copilot".to_owned()),
        models: vec![FauxModelDefinition {
            id: "faux-github-copilot".to_owned(),
            name: None,
            reasoning: false,
            context_window: 1_000_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        ..FauxOptions::default()
    })
    .expect("faux provider");

    let summary_or_final = |final_answer: &'static str| {
        FauxResponseStep::Factory(Box::new(move |context, _options, _state, _model| {
            let is_summary = context.messages().first().is_some_and(|message| {
                serde_json::to_value(message)
                    .ok()
                    .and_then(|value| {
                        value
                            .get("content")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_owned)
                    })
                    .is_some_and(|content| {
                        content.starts_with("You are a context summarization assistant.")
                    })
            });
            let text = if is_summary {
                "The old images have been reviewed. Continue with the recent task."
            } else {
                let serialized =
                    ovo_ai::json::to_string(&context.messages()).expect("context json");
                assert!(
                    !serialized.contains("\"type\":\"image\""),
                    "retried request still contains an image block"
                );
                final_answer
            };
            let message =
                faux_assistant_message_with(vec![faux_text(text)], &FauxMessageOptions::default());
            Box::pin(async move { Ok(message) })
        }))
    };
    faux.set_responses(vec![
        FauxResponseStep::Factory(Box::new(|_context, _options, _state, _model| {
            Box::pin(async move { Err(COPILOT_413.to_owned()) })
        })),
        summary_or_final("Continued after compaction"),
        summary_or_final("Continued after compaction"),
        summary_or_final("Continued after compaction"),
    ]);

    let sources = sources();
    let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
    let mut session = store
        .create(&temp.path().to_string_lossy(), CreateOptions::default())
        .expect("session");
    let timestamp = 1_700_000_000_000;
    session
        .append(ovo_session::NewEntry::Message(user_message(
            "Review the old images",
            timestamp,
        )))
        .expect("seed user");
    let mut read_arguments = serde_json::Map::new();
    read_arguments.insert("path".to_owned(), serde_json::json!("old-images"));
    let mut tool_call = faux_assistant_message_with(
        vec![faux_tool_call("read", read_arguments, Some("read-images"))],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
            timestamp: Some(timestamp),
            ..FauxMessageOptions::default()
        },
    );
    tool_call.provider = "github-copilot".into();
    tool_call.model = "faux-github-copilot".to_owned();
    session
        .append(ovo_session::NewEntry::Message(
            ovo_agent::AgentMessage::Assistant(Box::new(tool_call)),
        ))
        .expect("seed tool call");
    let images = (0..140)
        .map(|_| {
            UserContentBlock::Image(ImageContent {
                data: "A".repeat(256),
                mime_type: "image/png".to_owned(),
            })
        })
        .collect();
    session
        .append(ovo_session::NewEntry::Message(
            ovo_agent::AgentMessage::ToolResult(ToolResultMessage {
                tool_call_id: "read-images".to_owned(),
                tool_name: "read".to_owned(),
                content: images,
                details: None,
                usage: None,
                nested_calls: None,
                is_error: false,
                timestamp,
                duration_ms: None,
            }),
        ))
        .expect("seed tool result");
    let mut reviewed = assistant_message("Finished reviewing the old images", timestamp);
    if let ovo_agent::AgentMessage::Assistant(assistant) = &mut reviewed {
        assistant.provider = "github-copilot".into();
        assistant.model = "faux-github-copilot".to_owned();
    }
    session
        .append(ovo_session::NewEntry::Message(reviewed))
        .expect("seed review answer");
    session
        .append(ovo_session::NewEntry::Message(user_message(
            &format!("Recent task notes: {}", "x".repeat(80_000)),
            timestamp,
        )))
        .expect("seed recent user");
    let mut ready = assistant_message("Ready to continue", timestamp);
    if let ovo_agent::AgentMessage::Assistant(assistant) = &mut ready {
        assistant.provider = "github-copilot".into();
        assistant.model = "faux-github-copilot".to_owned();
    }
    session
        .append(ovo_session::NewEntry::Message(ready))
        .expect("seed recent assistant");

    let runtime = runtime_for(temp.path(), &faux, session, sources).await;
    let mut run = support::prompt_run(
        &runtime,
        "Continue the task using the recent notes.".to_owned(),
        Vec::new(),
    )
    .await;
    let events = collect(&mut run).await;
    let starts = events
        .iter()
        .filter(|event| matches!(event, SessionEvent::CompactionStart { .. }))
        .count();
    assert_eq!(starts, 1, "compaction starts: {events:?}");
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::CompactionStart {
            reason: ovo_harness::agent_session::events::CompactionReason::Overflow
        }
    )));
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Overflow,
                aborted: false,
                will_retry: true,
                ..
            }
        )),
        "missing overflow compaction end: {events:?}"
    );
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::MessageEnd { message: ovo_agent::AgentMessage::Assistant(assistant) }
            if assistant.content.iter().any(|block| matches!(block, ovo_ai::types::content::AssistantContentBlock::Text(text) if text.text == "Continued after compaction"))
    )), "missing final answer: {events:?}");
    assert_eq!(
        faux.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .call_count,
        events
            .iter()
            .filter(|event| matches!(event, SessionEvent::CompactionStart { .. }))
            .count()
            + 2,
        "unexpected faux call count"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn length_recovery_and_exhaustion_messages_are_exact() {
    for final_is_error in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        let final_step = if final_is_error {
            FauxResponseStep::Message(Box::new({
                let mut message = length_message("still truncated");
                message.timestamp = i64::MAX / 2;
                message
            }))
        } else {
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![faux_text("recovered length")],
                &FauxMessageOptions::default(),
            )))
        };
        faux.set_responses(vec![
            FauxResponseStep::Message(Box::new(length_message("truncated"))),
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![faux_text("length summary")],
                &FauxMessageOptions::default(),
            ))),
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![faux_text("length turn prefix")],
                &FauxMessageOptions::default(),
            ))),
            final_step,
        ]);
        let runtime = compacting_runtime(temp.path(), &faux).await;
        let mut run = support::prompt_run(&runtime, "length please".to_owned(), Vec::new()).await;
        let events = collect(&mut run).await;
        if final_is_error {
            assert!(events.iter().any(|event| matches!(
                event,
                SessionEvent::CompactionEnd { error_message: Some(message), .. }
                    if message == "Truncated response recovery failed after one compact-and-retry attempt."
            )), "missing exact length exhaustion event: {events:?}");
        } else {
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    SessionEvent::CompactionEnd {
                        reason: ovo_harness::agent_session::events::CompactionReason::Overflow,
                        result: Some(_),
                        will_retry: true,
                        ..
                    }
                )),
                "missing length recovery compaction: {events:?}"
            );
        }
        runtime.close().await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn threshold_summarization_error_has_auto_compaction_prefix() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("answer")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(error_message("summary backend exploded"))),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&runtime, "threshold please".to_owned(), Vec::new()).await;
    let events = collect(&mut run).await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::CompactionEnd { error_message: Some(message), .. }
            if message == "Auto-compaction failed: Summarization failed: summary backend exploded"
    )), "missing exact summarization failure: {events:?}");
    runtime.close().await;
}

fn aborted_summary() -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(faux_assistant_message_with(
        vec![faux_text("partial summary")],
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::Aborted),
            ..FauxMessageOptions::default()
        },
    )))
}

/// parity: HARNESS-COMPACTION
#[tokio::test(start_paused = true)]
async fn aborted_summary_never_checkpoints() {
    for (steps, calls, retried) in [
        (
            vec![aborted_summary(), text_message("unexpected prefix")],
            1,
            false,
        ),
        (vec![text_message("history"), aborted_summary()], 2, false),
        (
            vec![
                FauxResponseStep::Message(Box::new(error_message("provider overloaded"))),
                aborted_summary(),
                text_message("unexpected prefix"),
            ],
            2,
            true,
        ),
    ] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        faux.set_responses(steps);
        let session = compacting_runtime(temp.path(), &faux).await;
        let path = session.session_file().expect("file");
        let bytes = std::fs::read(&path).expect("seed");
        let before = session.messages();
        let mut run = session.compact(None).await;
        let events = collect_compaction(&mut run).await;
        let result = run.outcome().await;
        assert!(
            matches!(result, Err(ovo_harness::CompactError::Cancelled)),
            "{result:?}"
        );
        assert!(matches!(
            events.last(),
            Some(SessionEvent::CompactionEnd {
                result: None,
                aborted: true,
                will_retry: false,
                error_message: None,
                ..
            })
        ));
        assert_eq!(
            events
                .iter()
                .any(|event| matches!(event, SessionEvent::SummarizationRetryFinished)),
            retried
        );
        assert_eq!(faux.state.lock().expect("provider").call_count, calls);
        assert_eq!(session.messages(), before);
        session.close().await;
        assert_eq!(std::fs::read(path).expect("history"), bytes);
    }
    local_abort_between_stages().await;
}

async fn local_abort_between_stages() {
    use ovo_harness::compaction::{
        CompactionSettings, SummarizationRequest, compact, prepare_compaction,
    };
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let session = compacting_runtime(temp.path(), &faux).await;
    let preparation = session
        .read_session(|manager| {
            let mut settings = CompactionSettings::default();
            settings.keep_recent_tokens = 1;
            prepare_compaction(&manager.session().branch_path(None), settings).expect("preparation")
        })
        .await
        .expect("read");
    assert!(
        preparation.is_split_turn && !preparation.messages_to_summarize.is_empty(),
        "both stages required"
    );
    let models = models_with(&faux);
    faux.set_responses(vec![
        text_message("completed history"),
        text_message("unexpected prefix"),
    ]);
    let stream = Arc::new(
        move |model: &ovo_ai::types::model::Model,
              _,
              options: ovo_ai::options::SimpleStreamOptions| {
            // A completed response can race cancellation and still report Stop.
            options.base.signal.expect("local signal").cancel();
            Ok(models.stream_simple(model, &ovo_ai::types::context::Context::default(), None))
        },
    );
    let request = SummarizationRequest::new(
        stream,
        faux.get_model().clone(),
        sources(),
        tokio_util::sync::CancellationToken::new(),
    );
    let result = compact(
        &preparation,
        &request,
        None,
        &mut ovo_ai::retry::RetryCallbacks::default(),
    )
    .await;
    assert_eq!(
        faux.state.lock().expect("provider").call_count,
        1,
        "prefix dispatched after cancellation"
    );
    assert!(
        matches!(
            result,
            Err(ovo_harness::compaction::SummarizationError::Cancelled)
        ),
        "expected cancellation after history"
    );
    session.close().await;
}

#[tokio::test(start_paused = true)]
async fn overflow_aborted_summary_never_checkpoints() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(error_message("prompt is too long"))),
        aborted_summary(),
        text_message("unexpected continuation"),
    ]);
    let session = compacting_runtime(temp.path(), &faux).await;
    let mut run = support::prompt_run(&session, "overflow".into(), vec![]).await;
    let events = collect(&mut run).await;
    run.outcome()
        .await
        .expect("provider abort is not a write failure");
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::CompactionEnd {
            result: None,
            aborted: true,
            will_retry: false,
            error_message: None,
            ..
        }
    )));
    assert_eq!(faux.state.lock().expect("provider").call_count, 2);
    assert!(
        !support::entries_from(&session, 0)
            .await
            .iter()
            .any(|entry| entry["type"] == "compaction")
    );
    session.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn manual_compact_success_nothing_already_and_prompt_gate() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("manual summary")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("manual turn prefix")],
            &FauxMessageOptions::default(),
        ))),
    ]);
    let compacting = compacting_runtime(temp.path(), &faux).await;
    let mut compaction = compacting.compact(Some("focus on files".to_owned())).await;
    let events = collect_compaction(&mut compaction).await;
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                result: Some(_),
                aborted: false,
                ..
            }
        )),
        "manual compaction did not succeed: {events:?}"
    );

    let already = compacting.compact(None).await.outcome().await;
    assert!(matches!(
        already,
        Err(ovo_harness::CompactError::AlreadyCompacted)
    ));

    let empty_temp = tempfile::tempdir().expect("tempdir");
    let empty_faux = provider();
    let empty_runtime = runtime(empty_temp.path(), &empty_faux).await;
    let nothing = empty_runtime.compact(None).await.outcome().await;
    assert!(matches!(
        nothing,
        Err(ovo_harness::CompactError::NothingToCompact)
    ));
    empty_runtime.close().await;
    compacting.close().await;
}

async fn collect_compaction(run: &mut ovo_harness::CompactionRun) -> Vec<SessionEvent> {
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    events
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn prompt_during_manual_compaction_is_rejected_and_abort_cancels() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![waiting_step(
        faux_assistant_message_with(vec![faux_text("too late")], &FauxMessageOptions::default()),
        Arc::clone(&entered),
    )]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut compaction = runtime.compact(None).await;
    entered.notified().await;
    assert!(matches!(
        runtime
            .prompt("blocked".to_owned(), ovo_harness::PromptOptions::default())
            .await,
        Err(ovo_harness::PromptError::Compacting)
    ));
    runtime.abort().await;
    let events = collect_compaction(&mut compaction).await;
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                aborted: true,
                error_message: None,
                ..
            }
        )),
        "manual cancellation event missing: {events:?}"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn compact_during_manual_compaction_cancels_it_before_recompacting() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![
        waiting_step(
            faux_assistant_message_with(
                vec![faux_text("cancelled summary")],
                &FauxMessageOptions::default(),
            ),
            Arc::clone(&entered),
        ),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("replacement summary")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("replacement turn prefix")],
            &FauxMessageOptions::default(),
        ))),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut first = runtime.compact(None).await;
    entered.notified().await;

    let mut second = runtime.compact(Some("replacement focus".to_owned())).await;
    let first_events = collect_compaction(&mut first).await;
    assert!(
        first_events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                aborted: true,
                error_message: None,
                ..
            }
        )),
        "first compaction was not cancelled: {first_events:?}"
    );
    let second_events = collect_compaction(&mut second).await;
    assert!(
        second_events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                result: Some(_),
                aborted: false,
                ..
            }
        )),
        "replacement compaction did not succeed: {second_events:?}"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn compact_during_active_run_aborts_it_before_compacting() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![
        waiting_step(
            faux_assistant_message_with(
                vec![faux_text("active answer")],
                &FauxMessageOptions::default(),
            ),
            Arc::clone(&entered),
        ),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("manual summary")],
            &FauxMessageOptions::default(),
        ))),
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("manual turn prefix")],
            &FauxMessageOptions::default(),
        ))),
    ]);
    let runtime = compacting_runtime(temp.path(), &faux).await;
    let mut active = support::prompt_run(&runtime, "active".to_owned(), Vec::new()).await;
    entered.notified().await;
    let mut compaction = runtime.compact(None).await;
    let active_events = collect(&mut active).await;
    assert!(
        active_events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: true }))
    );
    let compaction_events = collect_compaction(&mut compaction).await;
    assert!(
        compaction_events.iter().any(|event| matches!(
            event,
            SessionEvent::CompactionEnd {
                result: Some(_),
                aborted: false,
                ..
            }
        )),
        "manual compaction after abort failed: {compaction_events:?}"
    );
    let lines = session_lines(temp.path());
    let aborted_index = lines
        .iter()
        .rposition(|line| {
            line.get("type").and_then(serde_json::Value::as_str) == Some("message")
                && line
                    .get("message")
                    .and_then(|message| message.get("stopReason"))
                    .and_then(serde_json::Value::as_str)
                    == Some("aborted")
        })
        .expect("aborted assistant entry");
    let compaction_index = lines
        .iter()
        .rposition(|line| {
            line.get("type").and_then(serde_json::Value::as_str) == Some("compaction")
        })
        .expect("compaction entry");
    assert!(
        aborted_index < compaction_index,
        "aborted assistant must precede compaction (#7253)"
    );
    runtime.close().await;
}
