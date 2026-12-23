//! `HOST-ASSEMBLY`: one typed start path reports startup diagnostics in
//! the command line's order.

use std::sync::{Arc, Mutex};

use ovo_harness::diagnostics::Diagnostic;
use ovo_host::{HostOptions, ModelSelection, ResourceSelection, SessionMode, start};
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
    let temp = tempfile::tempdir().expect("tempdir");
    let work = temp.path().join("work");
    let agent = temp.path().join("agent");
    std::fs::create_dir_all(&work).expect("work");
    std::fs::create_dir_all(&agent).expect("agent");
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
    options.model = ModelSelection::default();
    options.model.provider = Some("faux".to_owned());
    options.model.pattern = Some("custom".to_owned());
    options.resources = ResourceSelection::default();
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
