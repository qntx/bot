//! Produce the ovo-runtime session fixtures pi will open and continue, in
//! the exact format of `crates/ovo-cli/tests/fixtures/interop/ovo-written/`
//! (design §6.3): byte-equal against
//! `crates/ovo-harness/tests/fixtures/interop/ovo-runtime/`;
//! `OVO_UPDATE_FIXTURES=1` rewrites them.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_config::SettingsManager;
use ovo_harness::{
    AgentSession, AgentSessionOptions, AgentSessionRuntime, CreatedSession, FactoryError,
    ForkPosition, SessionFactory, SessionRequest,
};
use ovo_session::{CreateOptions, SessionStore};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxModelDefinition, FauxOptions, FauxProvider, FauxResponseStep,
    FauxTokenSize, faux_assistant_message_with, faux_provider, faux_text,
};
use ovo_tools::LocalExecutor;
use serde_json::{Map, Value, json};

use super::support::{TokioSpawn, padded_root, prompt_to_end};

const T0: i64 = 1_767_323_045_678;

/// Deterministic sources for fixture production: frozen clock, counter
/// entry ids, counter `uuid_v7` session ids.
struct FixtureSources {
    counter: Mutex<u64>,
}

impl FixtureSources {
    fn new() -> Self {
        Self {
            counter: Mutex::new(0),
        }
    }
}

impl ovo_session::Sources for FixtureSources {
    fn now_ms(&self) -> i64 {
        T0
    }

    fn random_uuid(&self) -> String {
        let n = {
            let mut counter = self.counter.lock().expect("counter");
            *counter += 1;
            *counter
        };
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        let n = {
            let mut counter = self.counter.lock().expect("counter");
            *counter += 1;
            *counter
        };
        format!("019b7ca9-8f2e-7000-8000-{n:012x}")
    }
}

struct FixtureFactory {
    models: Arc<ovo_ai::models::Models>,
    sources: Arc<FixtureSources>,
    package_dir: PathBuf,
}

impl SessionFactory for FixtureFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
        Box::pin(async move {
            let options = AgentSessionOptions::new(
                request.cwd.clone(),
                Arc::clone(&self.models),
                SettingsManager::in_memory(Map::new()),
                Arc::new(LocalExecutor::new()),
                Arc::new(TokioSpawn),
                self.sources.clone(),
                self.package_dir.clone(),
            );
            match AgentSession::new(options, request.manager).await {
                Ok(session) => Ok(CreatedSession::new(session, Vec::new())),
                Err(error) => {
                    let boxed: FactoryError = Box::new(error);
                    Err(boxed)
                }
            }
        })
    }
}

fn text_response(text: &str) -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(faux_assistant_message_with(
        vec![faux_text(text)],
        &FauxMessageOptions {
            timestamp: Some(T0),
            ..FauxMessageOptions::default()
        },
    )))
}

fn response_json(text: &str) -> Value {
    json!({
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "api": "faux",
        "provider": "faux",
        "model": "faux-1",
        "usage": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                  "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
        "stopReason": "stop",
        "timestamp": T0,
    })
}

fn encoded_inner(root: &Path) -> String {
    let cwd = root.to_string_lossy().into_owned();
    let stripped = cwd.trim_prefix('/');
    stripped
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect()
}

struct FixtureRun {
    runtime: AgentSessionRuntime,
    faux: FauxProvider,
}

async fn start_fixture(root: &Path) -> FixtureRun {
    let work = root.join("work");
    let agent = root.join("agent");
    let sessions = root.join("sessions");
    for dir in [
        &work,
        &agent,
        &sessions,
        &root.join("home"),
        &root.join("tmp"),
    ] {
        std::fs::create_dir_all(dir).expect("mkdir");
    }
    let sources = Arc::new(FixtureSources::new());
    let faux = faux_provider(FauxOptions {
        api: Some("faux".to_owned()),
        provider: Some("faux".to_owned()),
        models: vec![FauxModelDefinition {
            id: "faux-1".to_owned(),
            name: None,
            reasoning: false,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        token_size: Some(FauxTokenSize {
            min: Some(4),
            max: Some(4),
        }),
        frozen_now_ms: Some(T0),
        ..FauxOptions::default()
    })
    .expect("faux");
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let store = SessionStore::new(&agent, sources.clone());
    let manager = store
        .create(&work.to_string_lossy(), {
            let mut options = CreateOptions::default();
            options.session_dir = Some(sessions.clone());
            options
        })
        .expect("session");
    let factory = Arc::new(FixtureFactory {
        models,
        sources,
        package_dir: PathBuf::from("/pi-package"),
    });
    let runtime =
        AgentSessionRuntime::start(store, factory, SessionRequest::new(work.clone(), manager))
            .await
            .expect("runtime start");
    FixtureRun { runtime, faux }
}

/// Normalize exactly like the ovo-written fixtures: the root as
/// `$ROOT`/`$ENCODED_ROOT`, wall-clock fields of tool results zeroed.
fn normalize_fixture(content: &str, root: &Path) -> String {
    let root_text = root.to_string_lossy().into_owned();
    let encoded = encoded_inner(root);
    let content = content
        .replace(&encoded, "$ENCODED_ROOT")
        .replace(&root_text, "$ROOT");
    let mut normalized = String::new();
    for line in content.lines().filter(|line| !line.is_empty()) {
        let mut json: Value = serde_json::from_str(line).expect("line");
        if json["message"]["role"].as_str() == Some("toolResult") {
            if json["message"].get("timestamp").is_some() {
                json["message"]["timestamp"] = Value::from(0);
            }
            if json["message"].get("durationMs").is_some() {
                json["message"]["durationMs"] = Value::from(0);
            }
            if let Some(details) = json["message"].get_mut("details")
                && details.get("wall_time_seconds").is_some()
            {
                details["wall_time_seconds"] = Value::from(0);
            }
        }
        normalized.push_str(&ovo_ai::json::to_string(&json).expect("line json"));
        normalized.push('\n');
    }
    normalized
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/interop/ovo-runtime")
}

fn check_fixture(name: &str, content: &str) {
    let fixture = fixtures_dir().join(format!("{name}.jsonl"));
    if std::env::var("OVO_UPDATE_FIXTURES").is_ok() {
        std::fs::write(&fixture, content).expect("rewrite fixture");
    } else {
        let expected = std::fs::read_to_string(&fixture).expect("committed fixture");
        assert_eq!(
            content, expected,
            "{name}: fixture drifted (OVO_UPDATE_FIXTURES=1 to rewrite)"
        );
    }
}

/// The continuation script pi will run against the ovo-written fixture is
/// part of the fixture surface: build it on every run and compare, writing
/// only under `OVO_UPDATE_FIXTURES` — a source-only edit of the continuation
/// (prompt, models or answer) is a drift exactly like a session-line drift.
fn check_next(name: &str, prompt: &str, answer: &str) {
    let next = json!({
        "prompt": prompt,
        "models": [{"id": "faux-1"}],
        "responses": [response_json(answer)],
    });
    let content = format!(
        "{}\n",
        ovo_ai::json::to_string_pretty(&next).expect("next json")
    );
    let fixture = fixtures_dir().join(format!("{name}.next.json"));
    if std::env::var("OVO_UPDATE_FIXTURES").is_ok() {
        std::fs::write(&fixture, &content).expect("rewrite next fixture");
    } else {
        let expected = std::fs::read_to_string(&fixture).expect("committed next fixture");
        assert_eq!(
            content, expected,
            "{name}.next.json: continuation drifted (OVO_UPDATE_FIXTURES=1 to rewrite)"
        );
    }
}

fn final_file_content(runtime: &AgentSessionRuntime, root: &Path) -> String {
    let file = runtime.session().session_file().expect("final file");
    let content = std::fs::read_to_string(&file).expect("final content");
    normalize_fixture(&content, root)
}

/// `runtime-fork`: two turns, fork before the second user message, one
/// more turn on the fork.
async fn scenario_runtime_fork(root: &Path) {
    let mut run = start_fixture(root).await;
    run.faux.set_responses(vec![
        text_response("First answer."),
        text_response("Second answer."),
    ]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "first question").await;
    prompt_to_end(&Arc::clone(run.runtime.session()), "second question").await;
    let second_user = run
        .runtime
        .session()
        .user_messages_for_forking()
        .await
        .expect("session read")
        .iter()
        .find(|message| message.text.contains("second question"))
        .expect("second user message")
        .entry_id
        .clone();
    let selected = run
        .runtime
        .fork(&second_user, ForkPosition::Before)
        .await
        .expect("fork")
        .into_applied()
        .expect("applied");
    assert_eq!(
        selected.as_deref(),
        Some("second question"),
        "fork keeps the selected leaf text"
    );
    run.faux.set_responses(vec![text_response("Fork answer.")]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "second question").await;
    let content = final_file_content(&run.runtime, root);
    run.runtime.dispose().await;
    check_fixture("runtime-fork", &content);
    check_next(
        "runtime-fork",
        "What did you answer first?",
        "First answer.",
    );
}

/// `runtime-clone`: two turns, fork `At` the leaf (upstream's clone), one
/// more turn on the clone.
async fn scenario_runtime_clone(root: &Path) {
    let mut run = start_fixture(root).await;
    run.faux
        .set_responses(vec![text_response("One."), text_response("Two.")]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "first question").await;
    prompt_to_end(&Arc::clone(run.runtime.session()), "second question").await;
    let leaf = run
        .runtime
        .session()
        .read_session(|manager| manager.session().leaf_id().map(str::to_owned))
        .await
        .expect("leaf")
        .expect("leaf id");
    let selected = run
        .runtime
        .fork(&leaf, ForkPosition::At)
        .await
        .expect("clone")
        .into_applied()
        .expect("applied");
    assert_eq!(selected, None, "a clone has no selected text");
    run.faux.set_responses(vec![text_response("Clone answer.")]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "clone question").await;
    let content = final_file_content(&run.runtime, root);
    run.runtime.dispose().await;
    check_fixture("runtime-clone", &content);
    check_next("runtime-clone", "What did you answer second?", "Two.");
}

/// `runtime-new-child`: one turn, `new_session` with the first file as
/// parent, one turn in the child.
async fn scenario_runtime_new_child(root: &Path) {
    let mut run = start_fixture(root).await;
    run.faux
        .set_responses(vec![text_response("Parent answer.")]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "parent question").await;
    let first_file = run
        .runtime
        .session()
        .session_file()
        .expect("first file")
        .to_string_lossy()
        .into_owned();
    run.runtime
        .new_session(Some(&first_file))
        .await
        .expect("new child session");
    run.faux.set_responses(vec![text_response("Child answer.")]);
    prompt_to_end(&Arc::clone(run.runtime.session()), "child question").await;
    let content = final_file_content(&run.runtime, root);
    run.runtime.dispose().await;
    check_fixture("runtime-new-child", &content);
    check_next(
        "runtime-new-child",
        "What did you answer in the child?",
        "Child answer.",
    );
}

fn scenario_root() -> (tempfile::TempDir, PathBuf) {
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
    let temp = tempfile::Builder::new()
        .prefix("ovo-runtime-interop-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    (temp, root)
}

/// parity: SESSION-FORK-CLONE
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn runtime_interop_fixtures() {
    let (_temp, root) = scenario_root();
    scenario_runtime_fork(&root).await;
    let (_temp, root) = scenario_root();
    scenario_runtime_clone(&root).await;
    let (_temp, root) = scenario_root();
    scenario_runtime_new_child(&root).await;
}
