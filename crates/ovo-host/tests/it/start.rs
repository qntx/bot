//! `HOST-ASSEMBLY`: one typed start path reports startup diagnostics in
//! the command line's order.

use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use ovo_harness::diagnostics::Diagnostic;
use ovo_host::{HostError, HostOptions, SessionMode, start};
use ovo_session::SystemSources;

fn faux_provider_with(
    responses: Vec<ovo_testkit::faux::FauxResponseStep>,
) -> Result<ovo_testkit::faux::FauxProvider, String> {
    let provider = ovo_testkit::faux::faux_provider(ovo_testkit::faux::FauxOptions {
        models: vec![ovo_testkit::faux::FauxModelDefinition {
            id: "faux-1".to_owned(),
            name: None,
            reasoning: false,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        ..ovo_testkit::faux::FauxOptions::default()
    })
    .map_err(|error| error.to_string())?;
    provider.set_responses(responses);
    Ok(provider)
}

fn register_faux(models: &ovo_ai::models::Models) -> Result<(), String> {
    let provider = faux_provider_with(Vec::new())?;
    models.set_provider(provider.provider);
    Ok(())
}

fn register_faux_text(text: &'static str) -> ovo_host::ProviderRegistration {
    Arc::new(move |models| {
        let response = ovo_testkit::faux::FauxResponseStep::Message(Box::new(
            ovo_testkit::faux::faux_assistant_message(vec![ovo_testkit::faux::faux_text(text)]),
        ));
        let provider = faux_provider_with(vec![response])?;
        models.set_provider(provider.provider);
        Ok(())
    })
}

fn push_diag(
    diagnostics: &Arc<Mutex<Vec<Diagnostic>>>,
) -> impl Fn(Diagnostic) + Send + Sync + 'static {
    let diagnostics = Arc::clone(diagnostics);
    move |diagnostic| {
        diagnostics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(diagnostic);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn starts_and_reports_settings_model_and_resource_warnings_in_order() {
    let (_temp, work, agent) = fixture();
    std::fs::write(agent.join("settings.json"), "{ not json").expect("settings");
    std::fs::write(agent.join("models.json"), "{ not json").expect("models");
    let prompt_directory = work.join("prompt-directory");
    std::fs::create_dir(&prompt_directory).expect("prompt directory");

    let diagnostics = Arc::new(Mutex::new(Vec::new()));
    let mut options = HostOptions::new(
        work.clone(),
        ovo_config::AgentDir::new(agent.clone()),
        Arc::new(SystemSources),
    );
    options.session.mode = SessionMode::InMemory;
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("custom".to_owned());
    options.resources.system_prompt = Some(prompt_directory.to_string_lossy().into_owned());
    options.providers.push(Arc::new(register_faux));

    let mut runtime = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect("host session starts");
    assert!(runtime.session().model().is_some());
    runtime.new_session(None).await.expect("replace");
    assert_eq!(
        runtime.take_unreported_diagnostics(),
        Vec::<Diagnostic>::new()
    );
    runtime.dispose().await;

    let diagnostics = diagnostics
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|diagnostic| format!("{}: {}", diagnostic.kind.as_str(), diagnostic.message))
        .collect::<Vec<_>>();
    assert_eq!(
        diagnostics,
        vec![
            "warning: Model \"custom\" not found for provider \"faux\". Using custom model id."
                .to_owned(),
            format!(
                "warning: Could not read system prompt file {}: not a regular file",
                prompt_directory.display()
            ),
            format!(
                "warning: Invalid settings file {}: key must be a string at line 1 column 3",
                agent.join("settings.json").display()
            ),
            format!(
                "warning: models.json error: Failed to parse models.json: key must be a string at line 1 column 3\n\nFile: {}",
                agent.join("models.json").display()
            ),
            #[cfg(windows)]
            "warning: Process sandbox unavailable on Windows. Commands are blocked.".to_owned(),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn terminal_error_is_reported_after_earlier_warnings() {
    let (_temp, work, agent) = fixture();
    let diagnostics = Arc::new(Mutex::new(Vec::new()));
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("custom".to_owned());
    options.tools.entries = Some(vec!["read".to_owned(), "+edit".to_owned()]);
    options.providers.push(Arc::new(register_faux));

    let error = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect_err("tool selection fails");
    assert!(matches!(error, HostError::ToolList(_)));

    let diagnostics = diagnostics
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|diagnostic| format!("{}: {}", diagnostic.kind.as_str(), diagnostic.message))
        .collect::<Vec<_>>();
    assert_eq!(
        diagnostics,
        vec![
            "warning: Model \"custom\" not found for provider \"faux\". Using custom model id."
                .to_owned(),
            "error: --tools: tool names cannot be mixed with +name or -name entries".to_owned(),
        ]
    );
}

struct NoopChat;

impl ovo_ai::provider::ChatApi for NoopChat {
    fn stream(
        &self,
        model: &ovo_ai::types::model::Model,
        _context: ovo_ai::transcript::TranscriptContext,
        _options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        ovo_ai::stream::AssistantStream::spawn(
            ovo_ai::types::message::AssistantMessage::empty(model, 0),
            8,
            |sender| async move {
                sender
                    .error(ovo_ai::stream::ErrorReason::Error, String::from("noop"))
                    .await
                    .ok();
            },
        )
        .expect("noop stream")
    }
}

fn synthetic_model(provider: &str, id: &str) -> ovo_ai::types::model::Model {
    serde_json::from_value(serde_json::json!({
        "id": id,
        "name": id,
        "api": "synthetic-api",
        "provider": provider,
        "baseUrl": "https://catalog.test/v1",
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "reasoning": false,
        "contextWindow": 128_000,
        "maxTokens": 16_384
    }))
    .expect("synthetic model")
}

fn register_synthetic_catalog_provider(
    network_fetches: Arc<std::sync::atomic::AtomicUsize>,
) -> ovo_host::ProviderRegistration {
    Arc::new(move |models| {
        let fetch_network = Arc::clone(&network_fetches);
        let spec = ovo_ai::provider::ProviderSpec {
            id: String::from("synthetic"),
            name: None,
            base_url: Some(String::from("https://catalog.test/v1")),
            headers: None,
            auth: ovo_ai::provider::ProviderAuth {
                api_key: Some(ovo_ai::auth::resolve::ApiKeyAuth::custom(
                    "Synthetic",
                    Arc::new(|_| {
                        Box::pin(async {
                            Ok(Some(ovo_ai::auth::types::AuthResult {
                                auth: ovo_ai::auth::types::ModelAuth::default(),
                                env: None,
                                source: None,
                            }))
                        })
                    }),
                )),
                oauth: None,
            },
            models: vec![ovo_ai::types::model::AnyModel::Chat(Box::new(
                synthetic_model("synthetic", "embedded-chat"),
            ))],
            api: Some(ovo_ai::provider::ApiDispatch::Single(Arc::new(NoopChat))),
            images: std::collections::BTreeMap::new(),
            classifiers: std::collections::BTreeMap::new(),
            fetch_models: Some(Arc::new(move |_context| {
                fetch_network.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async move {
                    vec![ovo_ai::types::model::AnyModel::Chat(Box::new(
                        synthetic_model("synthetic", "network-chat"),
                    ))]
                })
            })),
            filter_models: None,
            filter_all_models: None,
        };
        let provider =
            ovo_ai::provider::create_provider(spec).map_err(|error| error.to_string())?;
        models.set_provider(Arc::new(provider));
        Ok(())
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn stored_catalog_is_restored_before_model_selection_without_network() {
    let (_temp, work, agent) = fixture();
    let store = ovo_config::CatalogStore::new(&agent.join("models-store.json"));
    let mut remote_model = synthetic_model("synthetic", "remote-chat");
    remote_model.context_window = 64_001;
    let entry = ovo_ai::types::model::ModelsStoreEntry {
        models: vec![ovo_ai::types::model::AnyModel::Chat(Box::new(remote_model))],
        checked_at: Some(1_700_000_000_123),
        last_modified: Some(1_699_999_999_999),
        etag: Some(String::from("\"W/quoted\"")),
    };
    store
        .write("synthetic", &entry, || false)
        .expect("seed catalog");
    std::fs::write(
        agent.join("models.json"),
        r#"{"providers":{"synthetic":{"apiKey":"configured-key","modelOverrides":{"remote-chat":{"contextWindow":65002}}}}}"#,
    )
    .expect("models.json");
    let catalog_path = agent.join("models-store.json");
    let before = std::fs::read(&catalog_path).expect("seed bytes");

    let network_fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let diagnostics = Arc::new(Mutex::new(Vec::new()));
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("synthetic".to_owned());
    options.model.pattern = Some("remote-chat".to_owned());
    options
        .providers
        .push(register_synthetic_catalog_provider(Arc::clone(
            &network_fetches,
        )));

    let runtime = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect("host session starts");
    let selected = runtime.session().model().expect("selected model");
    assert_eq!(selected.provider.as_str(), "synthetic");
    assert_eq!(selected.id, "remote-chat");
    assert_eq!(selected.context_window, 65_002);
    runtime.dispose().await;

    assert_eq!(
        network_fetches.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "startup restore must not use the network"
    );
    assert_eq!(
        std::fs::read(&catalog_path).expect("catalog bytes"),
        before,
        "offline restore must not rewrite the validators"
    );
    assert!(
        diagnostics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .all(|diagnostic| {
                !diagnostic.message.contains("Model catalog restore failed")
                    && !diagnostic.message.contains("Using custom model id")
            }),
        "unexpected restore or custom-id diagnostic"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn corrupt_catalog_reports_model_source_and_keeps_embedded_models() {
    let (_temp, work, agent) = fixture();
    let catalog_path = agent.join("models-store.json");
    std::fs::write(&catalog_path, "{ not json").expect("corrupt catalog");
    let before = std::fs::read(&catalog_path).expect("corrupt bytes");

    let network_fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let diagnostics = Arc::new(Mutex::new(Vec::new()));
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("synthetic".to_owned());
    options.model.pattern = Some("embedded-chat".to_owned());
    options
        .providers
        .push(register_synthetic_catalog_provider(Arc::clone(
            &network_fetches,
        )));

    let runtime = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect("embedded model survives a corrupt catalog");
    assert_eq!(
        runtime.session().model().expect("selected model").id,
        "embedded-chat"
    );
    runtime.dispose().await;

    let diagnostics = diagnostics
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|diagnostic| format!("{}: {}", diagnostic.kind.as_str(), diagnostic.message))
        .collect::<Vec<_>>();
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic
            .starts_with("warning: Model catalog restore failed for synthetic: Model catalog store read failed for synthetic:")),
        "missing model-source restore diagnostic: {diagnostics:?}"
    );
    assert_eq!(network_fetches.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(
        std::fs::read(&catalog_path).expect("catalog bytes"),
        before,
        "a corrupt catalog must never be replaced"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn corrupt_catalog_warning_is_reported_when_model_selection_fails() {
    let (_temp, work, agent) = fixture();
    std::fs::write(agent.join("models-store.json"), "{ not json").expect("corrupt catalog");

    let network_fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let diagnostics = Arc::new(Mutex::new(Vec::new()));
    let mut options = in_memory_options(work, agent);
    options.model.pattern = Some("remote-chat".to_owned());
    options
        .providers
        .push(register_synthetic_catalog_provider(Arc::clone(
            &network_fetches,
        )));

    let error = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect_err("the catalog-only model is unavailable");
    let diagnostics = diagnostics
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|diagnostic| format!("{}: {}", diagnostic.kind.as_str(), diagnostic.message))
        .collect::<Vec<_>>();
    let restore = diagnostics.iter().position(|diagnostic| {
        diagnostic.starts_with("warning: Model catalog restore failed for synthetic:")
    });
    let failure = diagnostics
        .iter()
        .position(|diagnostic| diagnostic == &format!("error: {error}"));
    assert!(
        matches!((restore, failure), (Some(restore), Some(failure)) if restore < failure),
        "restore warning must precede the selection failure: {diagnostics:?}"
    );
}

struct RemoveDirOnDrop(std::path::PathBuf);

impl Drop for RemoveDirOnDrop {
    fn drop(&mut self) {
        if self.0.exists() {
            drop(std::fs::remove_dir_all(&self.0));
        }
    }
}

async fn prompt_once(runtime: &ovo_harness::AgentSessionRuntime) {
    let outcome = runtime
        .session()
        .prompt("hello".to_owned(), ovo_harness::PromptOptions::default())
        .await
        .expect("prompt starts");
    assert!(
        matches!(&outcome, ovo_harness::PromptOutcome::Started(_)),
        "faux prompt did not start"
    );
    if let ovo_harness::PromptOutcome::Started(mut run) = outcome {
        while run.next().await.is_some() {}
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn relative_session_directory_resolves_against_host_working_dir() {
    let (_temp, work, agent) = fixture();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let relative = format!("target/ovo-host-session-{}-{nanos}", std::process::id());
    let wrong_dir = std::env::current_dir()
        .expect("process cwd")
        .join(&relative);
    let _cleanup = RemoveDirOnDrop(wrong_dir.clone());

    let mut options = HostOptions::new(
        work.clone(),
        ovo_config::AgentDir::new(agent.clone()),
        Arc::new(SystemSources),
    );
    options.session.directory = Some(relative.clone());
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(register_faux_text("first"));

    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host session starts");
    prompt_once(&runtime).await;
    let file = runtime
        .session()
        .session_file()
        .expect("persisted session file");
    let expected_dir = work.join(&relative);
    assert!(file.is_absolute());
    assert_eq!(file.parent(), Some(expected_dir.as_path()));
    assert!(file.exists());
    assert!(!wrong_dir.exists());
    runtime.dispose().await;

    let mut continued = HostOptions::new(
        work,
        ovo_config::AgentDir::new(agent),
        Arc::new(SystemSources),
    );
    continued.session.mode = SessionMode::Continue;
    continued.session.directory = Some(relative);
    continued.model.provider = Some("faux".to_owned());
    continued.model.pattern = Some("faux-1".to_owned());
    continued.providers.push(Arc::new(register_faux));
    let continued_runtime = start(continued, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("continuation opens the custom session");
    assert_eq!(continued_runtime.session().session_file(), Some(file));
    continued_runtime.dispose().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn session_directory_is_one_path_for_create_continue_and_open() {
    for absolute in [false, true] {
        let (temp, work, agent) = fixture();
        let external_child = temp.path().join("external").join("child");
        std::fs::create_dir_all(&external_child).expect("external child");
        std::os::unix::fs::symlink(&external_child, work.join("link")).expect("symlink");
        let configured = if absolute {
            work.join("link/../saved").to_string_lossy().into_owned()
        } else {
            "link/../saved".to_owned()
        };
        let expected_dir = work.join("saved");
        let symlink_target_dir = temp.path().join("external").join("saved");

        let mut options = HostOptions::new(
            work.clone(),
            ovo_config::AgentDir::new(agent.clone()),
            Arc::new(SystemSources),
        );
        options.session.directory = Some(configured.clone());
        options.model.provider = Some("faux".to_owned());
        options.model.pattern = Some("faux-1".to_owned());
        options.providers.push(register_faux_text("first"));

        let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
            .await
            .expect("host session starts");
        prompt_once(&runtime).await;
        let file = runtime
            .session()
            .session_file()
            .expect("persisted session file");
        let id = runtime.session().session_id();
        assert_eq!(file.parent(), Some(expected_dir.as_path()));
        assert!(file.exists());
        assert!(!symlink_target_dir.exists());
        runtime.dispose().await;

        let mut continued = HostOptions::new(
            work.clone(),
            ovo_config::AgentDir::new(agent.clone()),
            Arc::new(SystemSources),
        );
        continued.session.mode = SessionMode::Continue;
        continued.session.directory = Some(configured.clone());
        continued.model.provider = Some("faux".to_owned());
        continued.model.pattern = Some("faux-1".to_owned());
        continued.providers.push(Arc::new(register_faux));
        let continued_runtime = start(continued, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
            .await
            .expect("continuation opens the custom session");
        assert_eq!(
            continued_runtime.session().session_file(),
            Some(file.clone())
        );
        continued_runtime.dispose().await;

        let mut opened = HostOptions::new(
            work,
            ovo_config::AgentDir::new(agent),
            Arc::new(SystemSources),
        );
        opened.session.mode = SessionMode::Open(id);
        opened.session.directory = Some(configured);
        opened.model.provider = Some("faux".to_owned());
        opened.model.pattern = Some("faux-1".to_owned());
        opened.providers.push(Arc::new(register_faux));
        let opened_runtime = start(opened, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
            .await
            .expect("open by id opens the custom session");
        assert_eq!(opened_runtime.session().session_file(), Some(file));
        opened_runtime.dispose().await;
        assert!(!symlink_target_dir.exists());
    }
}

/// Start one persisted session in `cwd` under the shared custom session
/// directory and return its id and file.
async fn create_shared_session(
    work: std::path::PathBuf,
    agent: std::path::PathBuf,
    shared_flag: &str,
) -> (String, std::path::PathBuf) {
    let mut options = HostOptions::new(
        work,
        ovo_config::AgentDir::new(agent),
        Arc::new(SystemSources),
    );
    options.session.directory = Some(shared_flag.to_owned());
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(register_faux_text("created"));
    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host session starts");
    prompt_once(&runtime).await;
    let id = runtime.session().session_id();
    let file = runtime
        .session()
        .session_file()
        .expect("persisted session file");
    runtime.dispose().await;
    (id, file)
}

/// Start one session opening `selector` under the shared custom session
/// directory.
async fn open_shared_session(
    work: std::path::PathBuf,
    agent: std::path::PathBuf,
    shared_flag: &str,
    selector: String,
) -> Result<ovo_harness::AgentSessionRuntime, HostError> {
    let mut options = HostOptions::new(
        work,
        ovo_config::AgentDir::new(agent),
        Arc::new(SystemSources),
    );
    options.session.directory = Some(shared_flag.to_owned());
    options.session.mode = SessionMode::Open(selector);
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(register_faux_text("opened"));
    start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {}).await
}

/// HOST-01: in a shared custom session directory holding one session per
/// project, the foreign session is cross-project for the id lookup but a
/// direct path is not.
#[tokio::test(flavor = "multi_thread")]
async fn other_project_id_is_distinct_from_direct_path() {
    let (temp, work, agent) = fixture();
    let foreign = temp.path().join("foreign");
    std::fs::create_dir(&foreign).expect("foreign cwd");
    let shared_flag = temp.path().join("shared").to_string_lossy().into_owned();
    let shared = temp.path().join("shared");

    let (local_id, local_file) =
        create_shared_session(work.clone(), agent.clone(), &shared_flag).await;
    let (foreign_id, foreign_file) =
        create_shared_session(foreign.clone(), agent.clone(), &shared_flag).await;
    assert_eq!(local_file.parent(), Some(shared.as_path()));
    assert_eq!(foreign_file.parent(), Some(shared.as_path()));

    // The local id opens.
    let local_opened =
        open_shared_session(work.clone(), agent.clone(), &shared_flag, local_id.clone())
            .await
            .expect("the local id opens");
    assert_eq!(local_opened.session().session_file(), Some(local_file));
    local_opened.dispose().await;

    // The foreign id and its distinguishing prefix are refused with the
    // verbatim header cwd, never an empty default. Time-ordered session ids
    // share their leading characters, so the prefix ends where the two ids
    // first differ.
    let expected = format!(
        "Session found in different project: {}. Forking a session into this directory is not available in ovo yet.",
        foreign.to_string_lossy()
    );
    let diverge = local_id
        .chars()
        .zip(foreign_id.chars())
        .position(|(left, right)| left != right)
        .expect("distinct session ids");
    let foreign_prefix = foreign_id
        .get(..=diverge)
        .expect("diverging prefix")
        .to_owned();
    for selector in [foreign_id, foreign_prefix] {
        let error = open_shared_session(work.clone(), agent.clone(), &shared_flag, selector)
            .await
            .expect_err("the foreign id is refused");
        assert!(matches!(error, HostError::SessionSelection(_)), "{error:?}");
        assert_eq!(error.to_string(), expected);
    }

    // The same foreign session opens by its explicit path.
    let opened = open_shared_session(
        work.clone(),
        agent.clone(),
        &shared_flag,
        foreign_file.to_string_lossy().into_owned(),
    )
    .await
    .expect("the foreign session opens by path");
    assert_eq!(opened.session().session_file(), Some(foreign_file.clone()));
    opened.dispose().await;

    // A prefix matching nothing is a clean not-found, not a refusal.
    let error = open_shared_session(
        work.clone(),
        agent.clone(),
        &shared_flag,
        "zzzzzzzz".to_owned(),
    )
    .await
    .expect_err("an unresolved prefix fails cleanly");
    assert!(matches!(error, HostError::SessionSelection(_)), "{error:?}");
    assert_eq!(error.to_string(), "No session found matching 'zzzzzzzz'");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn proxy_environment_child() {
    let Ok(root) = std::env::var("OVO_HOST_PROXY_FIXTURE") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let work = root.join("work");
    let agent = root.join("agent");
    let options = faux_options(work, agent);

    let result = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {}).await;
    let case = std::env::var("OVO_HOST_PROXY_CASE");
    assert!(
        matches!(case.as_deref(), Ok("unrelated" | "invalid-proxy")),
        "unknown proxy child case"
    );
    match case.as_deref() {
        Ok("unrelated") => {
            let runtime = result.expect("unrelated non-Unicode environment starts");
            runtime.dispose().await;
        }
        Ok("invalid-proxy") => {
            let error = result.expect_err("invalid proxy input is typed");
            assert_eq!(
                error.to_string(),
                "proxy environment variable HTTP_PROXY is not valid Unicode"
            );
            assert!(!error.to_string().contains('\u{fffd}'));
        }
        _ => {}
    }
}

#[cfg(unix)]
fn spawn_proxy_environment_child(
    case: &str,
    key: &str,
    value: std::ffi::OsString,
) -> std::process::Output {
    let temp = tempfile::tempdir().expect("tempdir");
    let work = temp.path().join("work");
    let agent = temp.path().join("agent");
    std::fs::create_dir_all(&work).expect("work");
    std::fs::create_dir_all(&agent).expect("agent");
    std::fs::write(
        agent.join("settings.json"),
        r#"{"httpProxy":"http://proxy:8080"}"#,
    )
    .expect("settings");
    std::process::Command::new(std::env::current_exe().expect("test binary"))
        .arg("start::proxy_environment_child")
        .arg("--exact")
        .arg("--test-threads=1")
        .env("OVO_HOST_PROXY_FIXTURE", temp.path())
        .env("OVO_HOST_PROXY_CASE", case)
        .env(key, value)
        .output()
        .expect("child test process")
}

#[cfg(unix)]
#[test]
fn unrelated_nonunicode_environment_does_not_abort_proxy_startup() {
    use std::os::unix::ffi::OsStringExt as _;

    let output = spawn_proxy_environment_child(
        "unrelated",
        "OVO_UNRELATED",
        std::ffi::OsString::from_vec(vec![0xff]),
    );
    assert!(
        output.status.success(),
        "child failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[test]
fn invalid_proxy_environment_is_a_value_free_typed_error() {
    use std::os::unix::ffi::OsStringExt as _;

    let output = spawn_proxy_environment_child(
        "invalid-proxy",
        "HTTP_PROXY",
        std::ffi::OsString::from_vec(vec![0xff]),
    );
    assert!(
        output.status.success(),
        "child failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let temp = tempfile::tempdir().expect("tempdir");
    let work = temp.path().join("work");
    let agent = temp.path().join("agent");
    std::fs::create_dir_all(&work).expect("work");
    std::fs::create_dir_all(&agent).expect("agent");
    (temp, work, agent)
}

fn in_memory_options(work: std::path::PathBuf, agent: std::path::PathBuf) -> HostOptions {
    let mut options = HostOptions::new(
        work,
        ovo_config::AgentDir::new(agent),
        Arc::new(SystemSources),
    );
    options.session.mode = SessionMode::InMemory;
    options
}

fn faux_options(work: std::path::PathBuf, agent: std::path::PathBuf) -> HostOptions {
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(Arc::new(register_faux));
    options
}

#[derive(Default)]
struct Recorder {
    accepts: bool,
    requests: Mutex<Vec<ovo_tools::ExecRequest>>,
}

impl ovo_tools::Executor for Recorder {
    fn accepts_sandbox_policy(&self) -> bool {
        self.accepts
    }

    fn open_stdio(
        &self,
        request: ovo_tools::ExecRequest,
    ) -> futures::future::BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>>
    {
        self.requests.lock().expect("requests").push(request);
        Box::pin(async { Err(ovo_tools::ExecError::Aborted) })
    }

    fn exec(&self, request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        let mut events = Vec::new();
        if matches!(request.command, ovo_tools::ExecCommand::Program { .. }) {
            events.push(ovo_tools::ExecEvent::Output("resolved\n".into()));
        }
        self.requests.lock().expect("requests").push(request);
        events.push(ovo_tools::ExecEvent::Exit(Ok(ovo_tools::ExecExit::new(
            Some(0),
        ))));
        Box::pin(futures::stream::iter(events))
    }
}

async fn run_bash(
    runtime: &ovo_harness::AgentSessionRuntime,
) -> Result<ovo_tools::UserBashResult, ovo_tools::UserBashError> {
    runtime
        .session()
        .execute_bash("true".into(), ovo_harness::BashExecutionOptions::default())
        .await
}

impl Recorder {
    fn take_request(&self) -> ovo_tools::ExecRequest {
        self.requests
            .lock()
            .expect("requests")
            .pop()
            .expect("dispatch")
    }
}

/// parity: MCP-TRANSPORT
#[tokio::test]
async fn mcp_stdio_sandbox() {
    let (_temp, work, agent) = fixture();
    for (accepts, policy) in [
        (false, "true"),
        (true, "null"),
        (true, "true"),
        (false, "false"),
    ] {
        std::fs::write(
            agent.join("settings.json"),
            format!(r#"{{"processSandbox":{policy}}}"#),
        )
        .expect("settings");
        let executor = Arc::new(Recorder {
            accepts,
            ..Recorder::default()
        });
        let runtime = start(
            faux_options(work.clone(), agent.clone()),
            Arc::<Recorder>::clone(&executor),
            |_| {},
        )
        .await
        .expect("session");
        let host = Arc::new(ovo_mcp::McpHost {
            executor: Arc::clone(runtime.session().session_executor()),
            cwd: work.clone(),
            home: work.clone(),
            agent: ovo_config::AgentDir::new(agent.clone()),
            env: Arc::new(ovo_ai::auth::env::MapEnv::new([])),
            runtime: tokio::runtime::Handle::current(),
            trusted: false,
        });
        let mut server = ovo_config::mcp::McpServer::stdio("local", "server");
        let refused = policy == "null" || (policy == "true" && !accepts);
        if refused {
            let direct =
                ovo_mcp::McpConnection::new(Arc::clone(&host), server.clone()).expect("direct");
            assert_eq!(
                direct
                    .connect(tokio_util::sync::CancellationToken::new())
                    .await,
                Err(ovo_mcp::McpError::Transport)
            );
        }
        if let ovo_config::mcp::McpTransport::Stdio { env, .. } = &mut server.transport {
            env.insert("LABEL".into(), serde_json::json!("!echo resolved"));
        }
        server.project = true;
        assert!(matches!(
            ovo_mcp::McpConnection::new(Arc::clone(&host), server.clone()),
            Err(ovo_mcp::McpError::Config)
        ));
        assert!(executor.requests.lock().expect("requests").is_empty());
        server.project = false;
        let client = ovo_mcp::McpConnection::new(host, server).expect("configured");
        let opened = client
            .connect(tokio_util::sync::CancellationToken::new())
            .await;
        if refused {
            assert_eq!(opened, Err(ovo_mcp::McpError::Config));
            assert!(executor.requests.lock().expect("requests").is_empty());
        } else {
            assert_eq!(opened, Err(ovo_mcp::McpError::Transport));
            let program = executor.take_request();
            let expression = executor.take_request();
            assert_eq!(
                program.policy.env.set,
                [("LABEL".into(), "resolved".into())]
            );
            assert_eq!(program.policy.sandbox.is_some(), policy == "true");
            assert_eq!(program.policy.sandbox, expression.policy.sandbox);
        }
        runtime.dispose().await;
    }
}

/// parity: EXT-CONTEXT
#[tokio::test]
async fn sandbox_session_policy() {
    let (_temp, work, agent) = fixture();
    let settings = agent.join("settings.json");
    let executor = Arc::new(Recorder {
        accepts: true,
        ..Recorder::default()
    });
    let mut options = faux_options(work.clone(), agent.clone());
    options.trust_override = Some(true);
    std::fs::create_dir(work.join(".ovo")).expect("project");
    let project = work.join(".ovo/settings.json");
    let on = r#"{"processSandbox":true}"#;
    let off = r#"{"processSandbox":false}"#;
    std::fs::write(&project, on).expect("project settings");
    for content in [None, Some(""), Some("{}"), Some(off)] {
        if let Some(content) = content {
            std::fs::write(&settings, content).expect("settings");
        }
        let runtime = start(options.clone(), Arc::<Recorder>::clone(&executor), |_| {})
            .await
            .expect("session");
        run_bash(&runtime).await.expect("off");
        assert_eq!(executor.take_request().policy.sandbox, None);
        runtime.dispose().await;
    }
    for invalid in [
        "{",
        r#"{"processSandbox":null}"#,
        r#"{"processSandbox":"true"}"#,
    ] {
        std::fs::write(&settings, invalid).expect("settings");
        let runtime = start(options.clone(), Arc::<Recorder>::clone(&executor), |_| {})
            .await
            .expect("session");
        let error = run_bash(&runtime)
            .await
            .expect_err("invalid policy blocks commands");
        assert_eq!(
            error.to_string(),
            "Cannot determine processSandbox from global settings. Command blocked."
        );
        assert!(executor.requests.lock().expect("requests").is_empty());
        runtime.dispose().await;
    }
    std::fs::write(&settings, on).expect("settings");
    std::fs::write(&project, off).expect("project settings");
    for (cwd, backend) in [
        (work.clone(), Arc::new(Recorder::default())),
        (work.join("missing"), Arc::clone(&executor)),
    ] {
        let refused = start(
            faux_options(cwd, agent.clone()),
            Arc::<Recorder>::clone(&backend),
            |_| {},
        )
        .await
        .expect("session");
        let error = run_bash(&refused).await.expect_err("unavailable");
        assert!(matches!(
            error,
            ovo_tools::UserBashError::Exec(ovo_tools::ExecError::SandboxUnavailable)
        ));
        assert!(backend.requests.lock().expect("requests").is_empty());
        let ext_err = refused
            .session()
            .extension_context()
            .exec(ovo_ext::ExecRequest::new("echo"))
            .await
            .expect_err("extension exec blocked by unavailable sandbox");
        assert_eq!(ext_err, ovo_ext::ExtensionError::SandboxDenied);
        assert!(backend.requests.lock().expect("requests").is_empty());
        refused.dispose().await;
    }

    let mut runtime = start(options, Arc::<Recorder>::clone(&executor), |_| {})
        .await
        .expect("session");
    std::fs::write(&settings, off).expect("settings");
    runtime.session().reload().await.expect("reload");
    run_bash(&runtime).await.expect("snapshot");
    let mut expected = ovo_tools::SandboxPolicy {
        writable_roots: vec![
            work.canonicalize().expect("work"),
            std::env::temp_dir().canonicalize().expect("temp"),
            #[cfg(unix)]
            std::path::Path::new("/tmp").canonicalize().expect("/tmp"),
        ],
        allow_network: false,
    };
    expected.writable_roots.dedup();
    assert_eq!(
        executor.take_request().policy.sandbox.as_ref(),
        Some(&expected)
    );
    runtime.new_session(None).await.expect("new session");
    run_bash(&runtime).await.expect("now off");
    assert_eq!(executor.take_request().policy.sandbox, None);
    std::fs::write(&settings, on).expect("settings");
    let other = work.join("replacement");
    std::fs::create_dir(&other).expect("other cwd");
    runtime
        .switch_session(&agent.join("other.jsonl"), Some(&other))
        .await
        .expect("switch");
    run_bash(&runtime).await.expect("replacement");
    *expected.writable_roots.first_mut().expect("cwd") =
        other.canonicalize().expect("replacement cwd");
    assert_eq!(executor.take_request().policy.sandbox, Some(expected));
    runtime.dispose().await;
}

#[cfg(windows)]
#[tokio::test]
async fn sandbox_windows_notice() {
    for (settings, blocked) in [
        ("{}", false),
        (r#"{"processSandbox":true}"#, true),
        (r#"{"processSandbox":null}"#, true),
    ] {
        let (_temp, work, agent) = fixture();
        std::fs::write(agent.join("settings.json"), settings).expect("settings");
        let diagnostics = Arc::new(Mutex::new(Vec::new()));
        let runtime = start(
            faux_options(work, agent),
            Arc::new(ovo_tools::LocalExecutor::new()),
            push_diag(&diagnostics),
        )
        .await
        .expect("session");
        let expected = if blocked {
            let error = run_bash(&runtime).await.expect_err("blocked");
            assert!(matches!(
                error,
                ovo_tools::UserBashError::Exec(
                    ovo_tools::ExecError::SandboxUnavailable | ovo_tools::ExecError::Backend(_)
                )
            ));
            "Process sandbox unavailable on Windows. Commands are blocked."
        } else {
            "Process sandbox unavailable on Windows. Commands run unrestricted."
        };
        assert_eq!(
            *diagnostics.lock().expect("warnings"),
            [Diagnostic::warning(expected)]
        );
        runtime.dispose().await;
    }
}

fn assert_tree_excludes(directory: &std::path::Path, needle: &[u8]) {
    for entry in std::fs::read_dir(directory).expect("directory") {
        let entry = entry.expect("entry");
        let path = entry.path();
        let file_type = entry.file_type().expect("file type");
        if file_type.is_dir() {
            assert_tree_excludes(&path, needle);
        } else if file_type.is_file() {
            let bytes = std::fs::read(&path).expect("file");
            assert!(
                !bytes.windows(needle.len()).any(|window| window == needle),
                "{} contains the runtime-only key",
                path.display()
            );
        }
    }
}

async fn start_error(options: HostOptions) -> HostError {
    start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect_err("host startup fails")
}

#[tokio::test(flavor = "multi_thread")]
async fn api_key_stays_runtime_only_and_out_of_debug_output() {
    let (_temp, work, agent) = fixture();
    let secret = "sk-host-runtime-only";
    let mut options = in_memory_options(work, agent.clone());
    options.session.mode = SessionMode::Create;
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("custom".to_owned());
    options.model.api_key = Some(secrecy::SecretString::from(secret.to_owned()));
    options.providers.push(Arc::new(register_faux));

    let debug = format!("{options:?}");
    assert!(!debug.contains(secret));
    assert!(debug.contains("<redacted>"));

    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host session starts");
    runtime.dispose().await;
    assert_tree_excludes(&agent, secret.as_bytes());
}

#[tokio::test(flavor = "multi_thread")]
async fn runtime_api_key_can_satisfy_a_model_when_auth_store_is_malformed() {
    let (_temp, work, agent) = fixture();
    std::fs::write(agent.join("auth.json"), "{ not json").expect("auth");
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.model.api_key = Some(secrecy::SecretString::from("sk-runtime".to_owned()));
    options.providers.push(Arc::new(register_faux));

    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("runtime key starts without reading malformed auth");
    runtime.dispose().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn selection_flag_combinations_are_typed_host_errors() {
    {
        let (_temp, work, agent) = fixture();
        let mut options = in_memory_options(work, agent);
        options.model.provider = Some("faux".to_owned());
        let error = start_error(options).await;
        assert!(matches!(error, HostError::ProviderRequiresModel { .. }));
        assert_eq!(
            error.to_string(),
            "--provider requires --model (for example: --provider faux --model <pattern>)"
        );
    }
    {
        let (_temp, work, agent) = fixture();
        let mut options = in_memory_options(work, agent);
        options.model.api_key = Some(secrecy::SecretString::from("sk".to_owned()));
        let error = start_error(options).await;
        assert!(matches!(error, HostError::ApiKeyRequiresModel));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn unknown_provider_is_a_typed_host_error() {
    let (_temp, work, agent) = fixture();
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("not-a-provider".to_owned());
    options.model.pattern = Some("model".to_owned());
    let error = start_error(options).await;
    assert!(matches!(
        error,
        HostError::Model(ovo_harness::model::ModelError::UnknownProvider { .. })
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn unknown_model_is_a_typed_host_error() {
    let (_temp, work, agent) = fixture();
    let mut options = in_memory_options(work, agent);
    options.model.pattern = Some("no-such-model-xyz".to_owned());
    let error = start_error(options).await;
    assert!(matches!(
        error,
        HostError::Model(ovo_harness::model::ModelError::NotFound { .. })
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn unreadable_trust_store_is_a_typed_host_error() {
    let (_temp, work, agent) = fixture();
    std::fs::write(agent.join("trust.json"), "{ not json").expect("trust");
    let error = start_error(in_memory_options(work, agent)).await;
    assert!(matches!(error, HostError::Trust(_)));
}

#[tokio::test(flavor = "multi_thread")]
async fn failing_authentication_store_is_a_typed_host_error() {
    let (_temp, work, agent) = fixture();
    std::fs::write(agent.join("auth.json"), "{ not json").expect("auth");
    let error = start_error(in_memory_options(work, agent)).await;
    assert!(matches!(
        error,
        HostError::Model(ovo_harness::model::ModelError::Auth(_))
    ));
}

/// parity: AI-PROVIDER-DYNAMIC
#[tokio::test(flavor = "multi_thread")]
async fn radius_configured_gateway_restores_offline() {
    let (_temp, work, agent) = fixture();
    std::fs::write(
        agent.join("models.json"),
        serde_json::json!({
            "providers": {
                "acme-radius": {
                    "oauth": "radius",
                    "name": "Acme Radius",
                    "baseUrl": "https://acme.radius.invalid/v1"
                }
            }
        })
        .to_string(),
    )
    .expect("models.json");
    std::fs::write(
        agent.join("models-store.json"),
        serde_json::json!({
            "acme-radius": {
                "checkedAt": 1,
                "models": [{
                    "id": "acme-chat",
                    "name": "Acme Chat",
                    "api": "pi-messages",
                    "provider": "acme-radius",
                    "baseUrl": "https://acme.radius.invalid/v1",
                    "reasoning": false,
                    "input": ["text"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": 128_000,
                    "maxTokens": 16384
                }]
            }
        })
        .to_string(),
    )
    .expect("models-store.json");
    let mut options = in_memory_options(work.clone(), agent.clone());
    options.model.provider = Some("acme-radius".to_owned());
    options.model.pattern = Some("acme-chat".to_owned());
    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("configured radius provider restores offline");
    let model = runtime.session().model().expect("selected model");
    assert_eq!(model.provider.as_str(), "acme-radius");
    assert_eq!(model.id.as_str(), "acme-chat");
    runtime.dispose().await;

    // Overriding the built-in "radius" provider with a custom baseUrl and no
    // stored catalog hides the shipped radius.pi.dev baseline models.
    let (_temp2, work2, agent2) = fixture();
    std::fs::write(
        agent2.join("models.json"),
        serde_json::json!({
            "providers": {
                "radius": {
                    "oauth": "radius",
                    "baseUrl": "https://private.radius.invalid/v1"
                }
            }
        })
        .to_string(),
    )
    .expect("models.json");
    let mut override_opts = in_memory_options(work2, agent2);
    override_opts.model.provider = Some("radius".to_owned());
    override_opts.model.pattern = Some("deepseek-v4.1-flash".to_owned());
    let error = start_error(override_opts).await;
    assert!(
        matches!(
            error,
            HostError::Model(ovo_harness::model::ModelError::UnknownProvider { ref provider })
                if provider == "radius"
        ),
        "custom radius gateway without stored catalog hides default baseline: {error:?}"
    );
}

struct HostExt {
    id: &'static str,
    kind: ovo_ext::ExtensionKind,
    log: Arc<Mutex<Vec<String>>>,
    skill_dir: std::path::PathBuf,
    prompt_dir: std::path::PathBuf,
}

impl ovo_ext::Extension for HostExt {
    fn id(&self) -> &str {
        self.id
    }
    fn kind(&self) -> ovo_ext::ExtensionKind {
        self.kind
    }
    fn register<'a>(
        &'a self,
        r: &'a mut ovo_ext::Registrar,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
        let id = self.id;
        let log = Arc::clone(&self.log);
        let skill = self.skill_dir.to_string_lossy().into_owned();
        let prompt = self.prompt_dir.to_string_lossy().into_owned();
        log.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(format!("register:{id}"));
        let l1 = Arc::clone(&log);
        r.on(ovo_ext::Handler::SessionStart(Box::new(move |ev, _| {
            l1.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("start:{id}:{:?}", ev.reason));
            Box::pin(async { Ok(()) })
        })));
        let l2 = Arc::clone(&log);
        r.on(ovo_ext::Handler::ResourcesDiscover(Box::new(move |ev| {
            l2.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("discover:{id}:{:?}", ev.reason));
            let skill = skill.clone();
            let prompt = prompt.clone();
            Box::pin(async move {
                Ok(ovo_ext::ResourcesDiscovery {
                    skill_paths: vec![skill],
                    prompt_paths: vec![prompt],
                })
            })
        })));
        Box::pin(async { Ok(()) })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Register,
    Shutdown,
    Start,
    Discover,
}

#[derive(Default)]
struct LifecycleProbe {
    pause: Mutex<Option<Phase>>,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    starts: Mutex<Vec<(usize, ovo_ext::SessionStartReason)>>,
    discoveries: Mutex<Vec<usize>>,
    worker: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    shutdowns: Mutex<Vec<ovo_ext::SessionShutdownReason>>,
    after_shutdown: Mutex<Vec<ovo_ext::SessionShutdownReason>>,
}

impl LifecycleProbe {
    fn start_worker(&self, stop: &tokio_util::sync::CancellationToken) {
        let done = self.worker.lock().expect("worker").take();
        if let Some(done) = done {
            let stop = stop.clone();
            tokio::spawn(async move {
                stop.cancelled().await;
                done.send(()).expect("worker joined");
            });
        }
    }

    async fn hit(&self, phase: Phase) {
        let pause = self.pause.lock().expect("phase").take_if(|p| *p == phase);
        if pause.is_some() {
            self.entered.notify_one();
            self.release.notified().await;
        }
    }
}

#[derive(Default)]
struct ReloadExtension {
    registrations: std::sync::atomic::AtomicUsize,
    inputs: Arc<Mutex<Vec<usize>>>,
    probe: Arc<LifecycleProbe>,
}

impl ovo_ext::Extension for ReloadExtension {
    fn id(&self) -> &'static str {
        "reload"
    }
    fn register<'a>(
        &'a self,
        r: &'a mut ovo_ext::Registrar,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
        let generation = self
            .registrations
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let log = Arc::clone(&self.inputs);
        let subscription = r.on(ovo_ext::Handler::Input(Box::new(move |_| {
            log.lock().expect("log").push(generation);
            Box::pin(async { Ok(ovo_ext::InputAction::Handled) })
        })));
        let stop = tokio_util::sync::CancellationToken::new();
        let worker = stop.clone();
        let shutdown_probe = Arc::clone(&self.probe);
        r.on(ovo_ext::Handler::SessionShutdown(Arc::new(move |event| {
            shutdown_probe
                .shutdowns
                .lock()
                .expect("shutdowns")
                .push(event.reason);
            stop.cancel();
            if event.reason == ovo_ext::SessionShutdownReason::Reload {
                subscription.unsubscribe();
            }
            let probe = Arc::clone(&shutdown_probe);
            Box::pin(async move {
                probe.hit(Phase::Shutdown).await;
                Ok(())
            })
        })));
        let after = Arc::clone(&self.probe);
        r.on(ovo_ext::Handler::SessionShutdown(Arc::new(move |event| {
            after
                .after_shutdown
                .lock()
                .expect("later listener")
                .push(event.reason);
            Box::pin(std::future::ready(Ok(())))
        })));
        let start_probe = Arc::clone(&self.probe);
        r.on(ovo_ext::Handler::SessionStart(Box::new(move |event, _| {
            let probe = Arc::clone(&start_probe);
            let reason = event.reason;
            probe.start_worker(&worker);
            Box::pin(async move {
                probe.hit(Phase::Start).await;
                probe
                    .starts
                    .lock()
                    .expect("starts")
                    .push((generation, reason));
                Ok(())
            })
        })));
        let discovery_probe = Arc::clone(&self.probe);
        r.on(ovo_ext::Handler::ResourcesDiscover(Box::new(move |_| {
            let probe = Arc::clone(&discovery_probe);
            Box::pin(async move {
                probe.hit(Phase::Discover).await;
                probe
                    .discoveries
                    .lock()
                    .expect("discoveries")
                    .push(generation);
                Ok(ovo_ext::ResourcesDiscovery::default())
            })
        })));
        Box::pin(async {
            self.probe.hit(Phase::Register).await;
            Ok(())
        })
    }
}

async fn paused_runtime(
    phase: Phase,
) -> (
    tempfile::TempDir,
    ovo_harness::AgentSessionRuntime,
    Arc<ReloadExtension>,
) {
    let (temp, work, agent) = fixture();
    let mut options = faux_options(work, agent);
    let factory = Arc::new(ReloadExtension::default());
    options
        .extensions
        .push(Arc::<ReloadExtension>::clone(&factory));
    let rt = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host");
    *factory.probe.pause.lock().expect("phase") = Some(phase);
    (temp, rt, factory)
}

async fn paused<F: Future>(probe: &LifecycleProbe, future: F) -> std::pin::Pin<Box<F>> {
    let mut future = Box::pin(future);
    let entered = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            () = probe.entered.notified() => true,
            _ = &mut future => false,
        }
    })
    .await
    .expect("transition stalled");
    assert!(entered, "transition did not reach pause");
    future
}

async fn assert_handled(
    rt: &ovo_harness::AgentSessionRuntime,
    factory: &ReloadExtension,
    generation: usize,
) {
    let prompt = rt
        .session()
        .prompt("handled".into(), ovo_harness::PromptOptions::default());
    assert!(
        matches!(
            tokio::time::timeout(std::time::Duration::from_secs(5), prompt)
                .await
                .expect("prompt stalled"),
            Ok(ovo_harness::PromptOutcome::Handled)
        ),
        "uninitialized listener"
    );
    assert_eq!(
        factory.inputs.lock().expect("inputs").last(),
        Some(&generation),
        "input ran on the wrong generation"
    );
    assert_eq!(
        factory
            .probe
            .discoveries
            .lock()
            .expect("discoveries")
            .last(),
        Some(&generation),
        "input preceded discovery"
    );
}

fn current_thread() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
}

fn start_on(
    runtime: &tokio::runtime::Runtime,
) -> (tempfile::TempDir, ovo_harness::AgentSessionRuntime) {
    let (temp, work, agent) = fixture();
    let host = runtime
        .block_on(start(
            faux_options(work, agent),
            Arc::new(ovo_tools::LocalExecutor::new()),
            |_| {},
        ))
        .expect("host");
    (temp, host)
}

async fn assert_disposed(session: &ovo_harness::AgentSession, dispose: impl Future<Output = ()>) {
    use futures::FutureExt as _;
    let mut observer = session.extensions().observe(2);
    tokio::time::timeout(std::time::Duration::from_secs(3), dispose)
        .await
        .expect("dispose stalled on an idle runtime");
    let name = session.session_name().await;
    assert!(
        matches!(name, Err(ovo_harness::WriteError::Closed)),
        "writer still open: {name:?}"
    );
    assert_eq!(
        observer.next().now_or_never(),
        Some(Some(ovo_ext::ObserveItem::Event(
            ovo_ext::ObservedEvent::SessionShutdown(ovo_ext::SessionShutdownReason::Quit)
        ))),
        "dispose returned before Quit"
    );
    assert!(
        observer.next().now_or_never().is_none(),
        "duplicate shutdown"
    );
}

/// parity: EXT-EVENTS
#[test]
fn extension_start_drop_outside_runtime() {
    let runtime = current_thread();
    for (phase, foreign) in [
        (Phase::Start, false),
        (Phase::Discover, false),
        (Phase::Discover, true),
        (Phase::Start, true),
    ] {
        let (_temp, work, agent) = fixture();
        let mut options = faux_options(work, agent);
        let factory = Arc::new(ReloadExtension::default());
        let (done, stopped) = tokio::sync::oneshot::channel();
        *factory.probe.worker.lock().expect("worker") = Some(done);
        *factory.probe.pause.lock().expect("pause") = Some(phase);
        options
            .extensions
            .push(Arc::<ReloadExtension>::clone(&factory));
        let pending = runtime.block_on(paused(
            &factory.probe,
            start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {}),
        ));
        if foreign {
            let unrelated = current_thread();
            let _entered = unrelated.enter();
            drop(pending);
        } else {
            drop(pending);
        }
        runtime.block_on(async {
            tokio::time::timeout(std::time::Duration::from_secs(3), stopped)
                .await
                .expect("startup worker leaked")
                .expect("worker stopped");
        });
        assert_eq!(
            *factory.probe.shutdowns.lock().expect("shutdowns"),
            [ovo_ext::SessionShutdownReason::Quit],
            "shutdown at {phase:?}"
        );
    }
    for stop in [false, true] {
        let startup = current_thread();
        let (_temp, host) = start_on(&startup);
        let retained = Arc::clone(host.session());
        if stop {
            drop(startup);
        }
        runtime.block_on(assert_disposed(&retained, host.dispose()));
    }
}

/// parity: EXT-EVENTS
#[test]
fn extension_dispose_worker_drop() {
    let startup = current_thread();
    let (_temp, host) = start_on(&startup);
    let retained = Arc::clone(host.session());
    let mut dispose = Box::pin(host.dispose());
    // On a current-thread runtime the scheduled worker cannot run during this poll.
    startup.block_on(async { assert!(futures::poll!(&mut dispose).is_pending()) });
    drop(startup);
    current_thread().block_on(assert_disposed(&retained, dispose));
}

/// parity: EXT-EVENTS
#[test]
fn extension_shutdown_worker_drop() {
    use ovo_ext::SessionShutdownReason::{New, Quit, Reload};
    for reason in [Quit, Reload, New] {
        lose_shutdown_worker(reason);
    }
}

fn lose_shutdown_worker(reason: ovo_ext::SessionShutdownReason) {
    use futures::FutureExt as _;
    use ovo_ext::{ExtensionError, ObserveItem, ObservedEvent, SessionShutdownReason};

    let startup = current_thread();
    let (_temp, mut host, factory) = startup.block_on(paused_runtime(Phase::Shutdown));
    let retained = Arc::clone(host.session());
    let mut observer = retained.extensions().observe(2);
    let errors = retained.extensions().notification_errors();
    let dispose = match reason {
        SessionShutdownReason::Quit => startup.block_on(paused(&factory.probe, host.dispose())),
        SessionShutdownReason::New => {
            drop(startup.block_on(paused(&factory.probe, host.new_session(None))));
            Box::pin(host.dispose())
        }
        SessionShutdownReason::Reload => {
            drop(startup.block_on(paused(&factory.probe, retained.reload())));
            Box::pin(host.dispose())
        }
        _ => unreachable!("unexpected test case"),
    };
    assert!(
        factory
            .probe
            .after_shutdown
            .lock()
            .expect("later listener")
            .is_empty(),
        "listener order"
    );
    drop(startup);
    factory.probe.release.notify_one();
    current_thread().block_on(async {
        tokio::time::timeout(std::time::Duration::from_secs(3), dispose)
            .await
            .expect("shutdown recovery stalled");
        assert!(
            matches!(
                retained.session_name().await,
                Err(ovo_harness::WriteError::Closed)
            ),
            "writer still open"
        );
    });
    assert_eq!(
        *factory.probe.shutdowns.lock().expect("shutdowns"),
        [reason],
        "interrupted listener replayed"
    );
    assert_eq!(
        *factory.probe.after_shutdown.lock().expect("later listener"),
        [reason],
        "lost shutdown suffix"
    );
    assert_eq!(
        observer.next().now_or_never(),
        Some(Some(ObserveItem::Event(ObservedEvent::SessionShutdown(
            reason
        )))),
        "missing shutdown"
    );
    assert!(
        observer.next().now_or_never().is_none(),
        "duplicate shutdown"
    );
    assert_eq!(
        *errors.borrow(),
        Some(ExtensionError::At {
            owner: "reload".into(),
            event: "session_shutdown",
            source: Box::new(ExtensionError::Failed),
        }),
        "interrupted listener was not reported"
    );
}

/// parity: EXT-EVENTS
#[test]
fn extension_replacement_worker_drop() {
    for phase in [Phase::Start, Phase::Discover] {
        let runtime = current_thread();
        let (_temp, mut host, factory) = runtime.block_on(paused_runtime(phase));
        drop(runtime.block_on(paused(&factory.probe, host.new_session(None))));
        let installed = Arc::clone(host.session());
        drop(runtime);
        current_thread().block_on(assert_disposed(&installed, host.dispose()));
        assert_eq!(
            *factory.probe.shutdowns.lock().expect("shutdowns"),
            [
                ovo_ext::SessionShutdownReason::New,
                ovo_ext::SessionShutdownReason::Quit
            ],
            "shutdown at {phase:?}"
        );
    }
}

/// parity: EXT-EVENTS
#[test]
fn extension_handoff_transitions() {
    for stop in [false, true] {
        let startup = current_thread();
        let (_reload_dir, reload) = start_on(&startup);
        let (_replace_dir, mut replace) = start_on(&startup);
        if stop {
            drop(startup);
        }
        current_thread().block_on(async {
            let limit = std::time::Duration::from_secs(3);
            let retained = Arc::clone(reload.session());
            let previous = retained.extensions();
            tokio::time::timeout(limit, retained.reload())
                .await
                .expect("reload stalled")
                .expect("reload");
            assert!(
                !Arc::ptr_eq(&previous, &retained.extensions()),
                "stale registration"
            );
            assert_disposed(&retained, reload.dispose()).await;

            let old = Arc::clone(replace.session());
            let applied = tokio::time::timeout(limit, replace.new_session(None))
                .await
                .expect("replacement stalled")
                .expect("replace");
            assert!(!applied.is_cancelled(), "unexpected veto");
            assert!(
                matches!(
                    old.session_name().await,
                    Err(ovo_harness::WriteError::Closed)
                ),
                "old writer still open"
            );
            let next = Arc::clone(replace.session());
            assert_disposed(&next, replace.dispose()).await;
        });
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_reload_replacement_orders() {
    for replace_first in [true, false] {
        let (_temp, mut rt, factory) = paused_runtime(Phase::Register).await;
        let old = Arc::clone(rt.session());
        let reload = paused(&factory.probe, old.reload()).await;
        if replace_first {
            rt.new_session(None).await.expect("replace");
            let live = rt.session().extensions();
            factory.probe.release.notify_one();
            assert!(reload.await.is_err(), "retired reload succeeded");
            assert!(Arc::ptr_eq(&live, &rt.session().extensions()));
        } else {
            factory.probe.release.notify_one();
            reload.await.expect("reload");
            rt.new_session(None).await.expect("replace");
        }
        let generation = usize::from(!replace_first);
        assert_eq!(
            factory.probe.starts.lock().expect("starts").last(),
            Some(&(generation, ovo_ext::SessionStartReason::New))
        );
        assert_handled(&rt, &factory, generation).await;
        rt.dispose().await;
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_reload_cancel_orders() {
    for phase in [
        Phase::Register,
        Phase::Shutdown,
        Phase::Start,
        Phase::Discover,
    ] {
        let (_temp, rt, factory) = paused_runtime(phase).await;
        drop(paused(&factory.probe, rt.session().reload()).await);
        factory.probe.release.notify_one();
        let generation = usize::from(phase != Phase::Register);
        assert_handled(&rt, &factory, generation).await;
        assert_eq!(
            factory.probe.starts.lock().expect("starts").len(),
            generation + 1
        );
        rt.dispose().await;
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_replacement_cancel_orders() {
    for phase in [Phase::Discover, Phase::Start, Phase::Shutdown] {
        let (_temp, mut rt, factory) = paused_runtime(phase).await;
        let old_id = rt.session().session_id();
        drop(paused(&factory.probe, rt.new_session(None)).await);
        if phase != Phase::Shutdown {
            assert_ne!(
                rt.session().session_id(),
                old_id,
                "replacement lost at {phase:?}"
            );
        }
        factory.probe.release.notify_one();
        if phase != Phase::Shutdown {
            assert_handled(&rt, &factory, 0).await;
            assert_eq!(
                factory.probe.discoveries.lock().expect("discoveries").len(),
                2
            );
        }
        rt.new_session(None).await.expect("next replacement");
        assert_eq!(
            factory.probe.discoveries.lock().expect("discoveries").len(),
            3
        );
        assert_eq!(factory.probe.starts.lock().expect("starts").len(), 3);
        rt.dispose().await;
    }
}

/// parity: EXT-EVENTS
#[tokio::test]
async fn extension_reload_registration() {
    let (_temp, work, agent) = fixture();
    let mut options = faux_options(work, agent);
    let factory = Arc::new(ReloadExtension::default());
    options
        .extensions
        .push(Arc::<ReloadExtension>::clone(&factory));
    let mut rt = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host");
    for generation in 1..=2 {
        let previous = rt.session().extensions();
        let mut observer = previous.observe(1);
        rt.session().reload().await.expect("reload");
        let observed = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            (observer.next().await, observer.next().await)
        })
        .await
        .expect("retired observer still waiting");
        assert_eq!(
            observed,
            (
                Some(ovo_ext::ObserveItem::Event(
                    ovo_ext::ObservedEvent::SessionShutdown(ovo_ext::SessionShutdownReason::Reload,)
                )),
                None,
            ),
        );
        assert_eq!(
            factory
                .registrations
                .load(std::sync::atomic::Ordering::SeqCst),
            generation + 1,
            "reload did not invoke factory"
        );
        assert!(
            !Arc::ptr_eq(&previous, &rt.session().extensions()),
            "runner not replaced"
        );
        assert!(
            matches!(
                rt.session()
                    .prompt("handled".into(), ovo_harness::PromptOptions::default())
                    .await,
                Ok(ovo_harness::PromptOutcome::Handled)
            ),
            "fresh listener not active"
        );
    }
    let retired = Arc::clone(rt.session());
    rt.new_session(None).await.expect("replace");
    assert!(
        retired.reload().await.is_err(),
        "retired session reloaded the live runner"
    );
    assert!(
        matches!(
            rt.session()
                .prompt("handled".into(), ovo_harness::PromptOptions::default())
                .await,
            Ok(ovo_harness::PromptOutcome::Handled)
        ),
        "replacement used retired hooks"
    );
    assert_eq!(
        *factory.inputs.lock().expect("log"),
        [1, 2, 2],
        "wrong generation"
    );
    rt.dispose().await;
}

struct TrustExt {
    id: &'static str,
    decision: ovo_ext::TrustDecision,
    calls: Arc<Mutex<Vec<&'static str>>>,
}

impl ovo_ext::Extension for TrustExt {
    fn id(&self) -> &str {
        self.id
    }
    fn register<'a>(
        &'a self,
        r: &'a mut ovo_ext::Registrar,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
        let id = self.id;
        let decision = self.decision;
        let calls = Arc::clone(&self.calls);
        r.on(ovo_ext::Handler::ProjectTrust(Box::new(move |_| {
            calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(id);
            Box::pin(async move { Ok(decision) })
        })));
        Box::pin(async { Ok(()) })
    }
}

/// parity: EXT-EVENTS
#[tokio::test(flavor = "multi_thread")]
async fn extension_lifecycle_resources() {
    let (temp, work, agent) = fixture();
    let skill_dir = temp.path().join("ext-skills").join("hello");
    std::fs::create_dir_all(&skill_dir).expect("skill dir");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: ext-hello\ndescription: Extension skill\n---\nHello skill body.\n",
    )
    .expect("skill file");
    let prompt_dir = temp.path().join("ext-prompts");
    std::fs::create_dir_all(&prompt_dir).expect("prompt dir");
    std::fs::write(
        prompt_dir.join("ext-tmpl.md"),
        "---\ndescription: Extension prompt\n---\nPrompt body.\n",
    )
    .expect("prompt file");

    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut options = in_memory_options(work, agent);
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(Arc::new(register_faux));
    options.extensions = vec![
        Arc::new(HostExt {
            id: "active-ext",
            kind: ovo_ext::ExtensionKind::Linked,
            log: Arc::clone(&log),
            skill_dir: skill_dir.clone(),
            prompt_dir: prompt_dir.clone(),
        }),
        Arc::new(HostExt {
            id: "disabled-builtin",
            kind: ovo_ext::ExtensionKind::Builtin,
            log: Arc::clone(&log),
            skill_dir,
            prompt_dir,
        }),
    ];
    options.disabled_extensions = vec!["disabled-builtin".to_owned()];

    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("start with extension");
    let events = log
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        events,
        vec![
            "register:active-ext",
            "start:active-ext:Startup",
            "discover:active-ext:Startup",
        ]
    );
    let resources = runtime.session().resources();
    assert!(
        resources.skills.iter().any(|s| s.name == "ext-hello"),
        "missing ext skill: {:?}",
        resources.skills
    );
    assert!(
        resources.templates.iter().any(|t| t.name == "ext-tmpl"),
        "missing ext template: {:?}",
        resources.templates
    );
    assert!(
        runtime.session().system_prompt().contains("ext-hello"),
        "startup system_prompt missing discovered skill: {}",
        runtime.session().system_prompt()
    );
    log.lock().expect("log").clear();
    runtime.session().reload().await.expect("reload");
    assert_eq!(
        *log.lock().expect("log"),
        [
            "register:active-ext",
            "start:active-ext:Reload",
            "discover:active-ext:Reload",
        ],
        "reload must preserve disabled built-ins"
    );
    assert!(runtime.session().system_prompt().contains("ext-hello"));
    runtime.dispose().await;
}

/// parity: EXT-COMPOSE
#[tokio::test(flavor = "multi_thread")]
async fn extension_gate_trust() {
    let (_temp, work, agent) = fixture();
    let project_cfg = work.join(".ovo");
    std::fs::create_dir_all(project_cfg.join("skills/secret")).expect("skill dir");
    std::fs::write(
        project_cfg.join("settings.json"),
        r#"{"defaultThinkingLevel":"xhigh"}"#,
    )
    .expect("project settings");
    std::fs::write(
        project_cfg.join("skills/secret/SKILL.md"),
        "---\nname: untrusted-skill\ndescription: Must not load\n---\nHidden.\n",
    )
    .expect("skill");

    // Undecided falls through; first decisive No wins and remembers without overwriting.
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut options = in_memory_options(work.clone(), agent.clone());
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("faux-1".to_owned());
    options.providers.push(Arc::new(register_faux));
    options.extensions = vec![
        Arc::new(TrustExt {
            id: "ask",
            decision: ovo_ext::TrustDecision::Undecided,
            calls: Arc::clone(&calls),
        }),
        Arc::new(TrustExt {
            id: "deny",
            decision: ovo_ext::TrustDecision::No { remember: true },
            calls: Arc::clone(&calls),
        }),
        Arc::new(TrustExt {
            id: "never-called",
            decision: ovo_ext::TrustDecision::Yes { remember: true },
            calls: Arc::clone(&calls),
        }),
    ];
    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("start untrusted");
    assert_eq!(
        *calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec!["ask", "deny"]
    );
    assert!(
        runtime
            .session()
            .resources()
            .skills
            .iter()
            .all(|s| s.name != "untrusted-skill"),
        "untrusted project skill loaded"
    );
    let store = ovo_config::TrustStore::new(&ovo_config::AgentDir::new(agent.clone()));
    assert_eq!(store.get(&work).expect("trust"), Some(false));
    runtime.dispose().await;

    // Existing stored decision is preserved even if extension returns Yes { remember: true }.
    let mut options2 = in_memory_options(work.clone(), agent);
    options2.model.provider = Some("faux".to_owned());
    options2.model.pattern = Some("faux-1".to_owned());
    options2.providers.push(Arc::new(register_faux));
    options2.extensions = vec![Arc::new(TrustExt {
        id: "override-attempt",
        decision: ovo_ext::TrustDecision::Yes { remember: true },
        calls: Arc::new(Mutex::new(Vec::new())),
    })];
    let runtime2 = start(options2, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("start second");
    assert_eq!(store.get(&work).expect("trust still false"), Some(false));
    runtime2.dispose().await;

    // Finding 7: cross-cwd switch consults ProjectTrust even when defaultProjectTrust is always.
    assert_cross_cwd_trust_denial(work).await;

    // Non-interactive modes (Print/Json) force restricted TrustUi to has_ui=false with zero live calls.
    for mode in [ovo_ext::Mode::Print, ovo_ext::Mode::Json] {
        assert_noninteractive_trust_ui(mode).await;
    }
}

struct LiveTrustUi(std::sync::atomic::AtomicUsize);

impl ovo_ext::TrustUi for LiveTrustUi {
    fn has_ui(&self) -> bool {
        true
    }
    fn confirm(
        &self,
        _req: ovo_ext::ConfirmRequest,
    ) -> ovo_ai::provider::BoxFuture<'_, Option<bool>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Some(true) })
    }
    fn notify(&self, _message: String, _kind: ovo_ext::NotifyKind) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl ovo_ext::ExtensionUi for LiveTrustUi {
    fn select(
        &self,
        _req: ovo_ext::SelectRequest,
    ) -> ovo_ai::provider::BoxFuture<'_, Option<String>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Some("x".to_owned()) })
    }
    fn input(
        &self,
        _req: ovo_ext::InputRequest,
    ) -> ovo_ai::provider::BoxFuture<'_, Option<String>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Some("x".to_owned()) })
    }
    fn editor(
        &self,
        _req: ovo_ext::EditorRequest,
    ) -> ovo_ai::provider::BoxFuture<'_, Option<String>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Some("x".to_owned()) })
    }
    fn set_status(&self, _key: String, _text: Option<String>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    fn set_widget(
        &self,
        _key: String,
        _lines: Option<Vec<String>>,
        _placement: Option<ovo_ext::WidgetPlacement>,
    ) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    fn set_title(&self, _title: String) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    fn set_editor_text(&self, _text: String) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

struct CheckTrustUi(Arc<std::sync::atomic::AtomicBool>);

impl ovo_ext::Extension for CheckTrustUi {
    fn id(&self) -> &'static str {
        "check-trust-ui"
    }
    fn register<'a>(
        &'a self,
        r: &'a mut ovo_ext::Registrar,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
        let saw = Arc::clone(&self.0);
        r.on(ovo_ext::Handler::ProjectTrust(Box::new(move |event| {
            let saw = Arc::clone(&saw);
            Box::pin(async move {
                assert!(
                    !event.ui.has_ui(),
                    "noninteractive TrustUi must report has_ui=false"
                );
                assert_eq!(
                    event
                        .ui
                        .confirm(ovo_ext::ConfirmRequest {
                            title: "trust".to_owned(),
                            message: "allow?".to_owned(),
                            timeout: None,
                        })
                        .await,
                    None,
                    "noninteractive TrustUi confirm must return None"
                );
                event
                    .ui
                    .notify("nope".to_owned(), ovo_ext::NotifyKind::Warning);
                saw.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(ovo_ext::TrustDecision::No { remember: false })
            })
        })));
        Box::pin(async { Ok(()) })
    }
}

async fn assert_noninteractive_trust_ui(mode: ovo_ext::Mode) {
    let (_tmp_ui, work_ui, agent_ui) = fixture();
    std::fs::create_dir_all(work_ui.join(".ovo/skills/s")).expect("skill dir");
    std::fs::write(
        work_ui.join(".ovo/skills/s/SKILL.md"),
        "---\nname: s\ndescription: d\n---\nb\n",
    )
    .expect("skill");
    let live_ui = Arc::new(LiveTrustUi(std::sync::atomic::AtomicUsize::new(0)));
    let saw_trust = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut opts = in_memory_options(work_ui, agent_ui);
    opts.mode = mode;
    let live_copy = Arc::clone(&live_ui);
    opts.ui = live_copy;
    opts.model.provider = Some("faux".to_owned());
    opts.model.pattern = Some("faux-1".to_owned());
    opts.providers.push(Arc::new(register_faux));
    opts.extensions = vec![Arc::new(CheckTrustUi(Arc::clone(&saw_trust)))];
    let rt = start(opts, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("start noninteractive trust");
    assert!(
        saw_trust.load(std::sync::atomic::Ordering::SeqCst),
        "project_trust handler did not run"
    );
    assert_eq!(
        live_ui.0.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "live UI must not be called in noninteractive mode"
    );
    rt.dispose().await;
}

async fn assert_cross_cwd_trust_denial(work: std::path::PathBuf) {
    let (_temp_b, work_b, agent_b) = fixture();
    let cfg_b = work_b.join(".ovo");
    std::fs::create_dir_all(cfg_b.join("skills/secret")).expect("skill dir b");
    std::fs::write(
        cfg_b.join("settings.json"),
        r#"{"defaultThinkingLevel":"xhigh"}"#,
    )
    .expect("project settings b");
    std::fs::write(
        cfg_b.join("skills/secret/SKILL.md"),
        "---\nname: untrusted-b\ndescription: Must not load\n---\nHidden.\n",
    )
    .expect("skill b");
    std::fs::write(
        agent_b.join("settings.json"),
        r#"{"defaultProjectTrust":"always"}"#,
    )
    .expect("global settings");
    let store_b = ovo_session::SessionStore::new(&agent_b, Arc::new(SystemSources));
    let session_b = store_b
        .create(
            &work_b.to_string_lossy(),
            ovo_session::CreateOptions::default(),
        )
        .expect("session b");
    let path_b = session_b.session_file().expect("file b").to_path_buf();
    let mut options3 = in_memory_options(work, agent_b);
    options3.model.provider = Some("faux".to_owned());
    options3.model.pattern = Some("faux-1".to_owned());
    options3.providers.push(Arc::new(register_faux));
    options3.extensions = vec![Arc::new(TrustExt {
        id: "deny-cross-cwd",
        decision: ovo_ext::TrustDecision::No { remember: false },
        calls: Arc::new(Mutex::new(Vec::new())),
    })];
    let mut runtime3 = start(options3, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("start dir_a");
    let switched = runtime3
        .switch_session(&path_b, Some(&work_b))
        .await
        .expect("switch to dir_b");
    assert!(
        matches!(switched, ovo_harness::TransitionOutcome::Applied(())),
        "cross-cwd switch should apply"
    );
    assert!(
        runtime3
            .session()
            .resources()
            .skills
            .iter()
            .all(|s| s.name != "untrusted-b"),
        "cross-cwd untrusted skill loaded"
    );
    runtime3.dispose().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn google_ai_ultra_provider_is_registered_only_when_client_is_supplied() {
    let (_temp, work, agent) = fixture();
    let mut absent_opts = in_memory_options(work.clone(), agent.clone());
    absent_opts.model.provider = Some("faux".to_owned());
    absent_opts.model.pattern = Some("faux-1".to_owned());
    absent_opts.providers.push(Arc::new(register_faux));
    let absent_runtime = start(
        absent_opts,
        Arc::new(ovo_tools::LocalExecutor::new()),
        |_| {},
    )
    .await
    .expect("start without google_ai_ultra");
    assert!(
        absent_runtime
            .session()
            .models()
            .get_provider("google-ai-ultra")
            .is_none(),
        "default HostOptions must omit google-ai-ultra"
    );
    absent_runtime.dispose().await;

    let mut present_opts = in_memory_options(work, agent);
    present_opts.model.provider = Some("faux".to_owned());
    present_opts.model.pattern = Some("faux-1".to_owned());
    present_opts.providers.push(Arc::new(register_faux));
    present_opts.google_ai_ultra = Some(ovo_ai::providers::GoogleAiUltraClient {
        client_id: String::from("synthetic-host-client"),
        client_secret: secrecy::SecretString::from(String::from("synthetic-host-secret")),
    });
    assert!(
        !format!("{present_opts:?}").contains("synthetic-host-secret"),
        "HostOptions Debug must redact google_ai_ultra client_secret"
    );
    let present_runtime = start(
        present_opts,
        Arc::new(ovo_tools::LocalExecutor::new()),
        |_| {},
    )
    .await
    .expect("start with google_ai_ultra");
    let provider = present_runtime
        .session()
        .models()
        .get_provider("google-ai-ultra")
        .expect("google-ai-ultra must be registered when client is supplied");
    assert!(
        provider.auth().oauth.is_some(),
        "google-ai-ultra must carry OAuth auth"
    );
    assert!(
        !provider.get_models().is_empty(),
        "google-ai-ultra must expose embedded catalog models"
    );
    present_runtime.dispose().await;
}
