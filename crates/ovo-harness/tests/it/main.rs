//! Harness integration tests.

#![expect(
    clippy::panic,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::clone_on_ref_ptr,
    clippy::excessive_nesting,
    clippy::shadow_unrelated,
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

mod resources_trust;
mod resources_vectors;
mod session_vectors;

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_config::SettingsManager;
use ovo_harness::{RuntimeOptions, SessionEvent, SessionRuntime};
use ovo_session::{CreateOptions, OpenOptions, SessionManager, SessionStore, SystemSources};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with,
    faux_provider, faux_text,
};
use ovo_tools::LocalExecutor;

struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}

fn provider() -> FauxProvider {
    faux_provider(FauxOptions::default()).expect("faux provider")
}

fn text_message(text: &str) -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(faux_assistant_message_with(
        vec![faux_text(text)],
        &FauxMessageOptions::default(),
    )))
}

fn models_with(faux: &FauxProvider) -> Arc<ovo_ai::models::Models> {
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    models
}

fn sources() -> Arc<dyn ovo_session::Sources> {
    Arc::new(SystemSources)
}

async fn runtime_for(
    cwd: &std::path::Path,
    faux: &FauxProvider,
    session: SessionManager,
    sources: Arc<dyn ovo_session::Sources>,
) -> SessionRuntime {
    let options = RuntimeOptions::new(
        cwd.to_path_buf(),
        models_with(faux),
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        cwd.to_path_buf(),
    );
    SessionRuntime::new(options, session)
        .await
        .expect("runtime")
}

async fn runtime(cwd: &std::path::Path, faux: &FauxProvider) -> SessionRuntime {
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
    let mut run = runtime
        .prompt("say hello".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let mut run = runtime
        .prompt("read then edit input.txt".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_text("temporary")],
            &FauxMessageOptions {
                stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                error_message: Some("provider overloaded".to_owned()),
                ..FauxMessageOptions::default()
            },
        ))),
        text_message("recovered"),
    ]);
    let runtime = runtime(temp.path(), &faux).await;
    let mut run = runtime
        .prompt("retry".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let assistants = runtime
        .messages()
        .iter()
        .filter(|message| matches!(message, ovo_agent::AgentMessage::Assistant(_)))
        .count();
    assert_eq!(assistants, 1);
    runtime.close().await;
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
    let mut run = first
        .prompt("one".to_owned(), Vec::new())
        .await
        .expect("prompt");
    collect(&mut run).await;
    first.close().await;

    let second_sources = sources();
    let reopened_store = SessionStore::new(temp.path().join("agent"), Arc::clone(&second_sources));
    let reopened = reopened_store
        .open(&file, OpenOptions::default())
        .expect("reopen");
    let second = runtime_for(temp.path(), &faux, reopened, second_sources).await;
    assert!(second.model_fallback_message().is_none());
    let mut run = second
        .prompt("two".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let mut run = runtime
        .prompt("run sleep".to_owned(), Vec::new())
        .await
        .expect("prompt");
    let mut abort = None;
    while let Some(event) = run.next().await {
        if matches!(event, SessionEvent::ToolExecutionStart { .. }) && abort.is_none() {
            let aborting = Arc::clone(&runtime);
            abort = Some(tokio::spawn(async move { aborting.abort().await }));
        }
        if matches!(event, SessionEvent::AgentSettled { aborted: true }) {
            break;
        }
    }
    abort.expect("abort task").await.expect("abort task");
    let last = runtime.messages().last().map(message_json);
    assert!(last.is_some());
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
    let mut run = runtime
        .prompt("run sleep".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
        .prompt("first".to_owned(), Vec::new())
        .await
        .expect("first prompt starts");
    // Yield so the spawned run marks itself active before the second prompt.
    tokio::task::yield_now().await;
    let error = runtime
        .prompt("second".to_owned(), Vec::new())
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
    let options = RuntimeOptions::new(
        temp.path().to_path_buf(),
        empty_models,
        SettingsManager::in_memory(serde_json::Map::new()),
        Arc::new(LocalExecutor::new()),
        Arc::new(TokioSpawn),
        sources,
        temp.path().to_path_buf(),
    );
    let runtime = SessionRuntime::new(options, session)
        .await
        .expect("runtime");
    assert!(runtime.model().is_none());
    let fallback = runtime.model_fallback_message().expect("fallback message");
    assert!(
        fallback.starts_with("No models available."),
        "fallback: {fallback}"
    );
    let error = runtime
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect_err("no model selected");
    assert!(
        error.to_string().starts_with("No model selected."),
        "error: {error}"
    );
    runtime.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn abort_during_retry_backoff_cancels_the_retry() {
    use ovo_ai::types::content::StopReason;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            Vec::new(),
            &FauxMessageOptions {
                stop_reason: Some(StopReason::Error),
                error_message: Some("529 overloaded_error: Overloaded".to_owned()),
                ..FauxMessageOptions::default()
            },
        ))),
        text_message("retried"),
    ]);
    let runtime = runtime(temp.path(), &faux).await;
    let mut run = runtime
        .prompt("try".to_owned(), Vec::new())
        .await
        .expect("prompt");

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
    let mut options = RuntimeOptions::new(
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
    let runtime = SessionRuntime::new(options, session)
        .await
        .expect("runtime");
    assert_eq!(runtime.active_tool_names(), vec!["read", "grep", "ls"]);

    let mut run = runtime
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let options = RuntimeOptions::new(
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
    let runtime = SessionRuntime::new(options, session)
        .await
        .expect("runtime");
    let mut run = runtime
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
type CapturedRequestOptions = Arc<std::sync::Mutex<Vec<(Option<u64>, Option<u32>)>>>;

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
    let options = RuntimeOptions::new(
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
    let runtime = SessionRuntime::new(options, session)
        .await
        .expect("runtime");
    let mut run = runtime
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let options2 = RuntimeOptions::new(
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
    let runtime2 = SessionRuntime::new(options2, session2)
        .await
        .expect("runtime");
    let mut run2 = runtime2
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect("prompt");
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
    let options = RuntimeOptions::new(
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
    let runtime = SessionRuntime::new(options, session)
        .await
        .expect("runtime");
    let mut run = runtime
        .prompt("hi".to_owned(), Vec::new())
        .await
        .expect("prompt");
    let events = collect(&mut run).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::AgentSettled { aborted: false })),
        "events: {events:?}"
    );
    runtime.close().await;
}
