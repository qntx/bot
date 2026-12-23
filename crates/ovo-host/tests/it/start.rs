//! `HOST-ASSEMBLY`: one typed start path reports startup diagnostics in
//! the command line's order.

use std::sync::{Arc, Mutex};

use ovo_harness::diagnostics::Diagnostic;
use ovo_host::{HostError, HostOptions, SessionMode, start};
use ovo_session::SystemSources;

fn register_faux(models: &ovo_ai::models::Models) -> Result<(), String> {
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
    models.set_provider(provider.provider);
    Ok(())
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

    let runtime = start(
        options,
        Arc::new(ovo_tools::LocalExecutor::new()),
        push_diag(&diagnostics),
    )
    .await
    .expect("host session starts");
    assert!(runtime.session().model().is_some());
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
        ]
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
async fn unknown_model_is_a_typed_host_error() {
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
