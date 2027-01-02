// Ported from earendil-works/pi packages/coding-agent/src/core/http-dispatcher.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
//! Session assembly and runtime start.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::future::BoxFuture;
use ovo_ai::models::CreateModelsOptions;
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::diagnostics::{Diagnostic, collect_settings_diagnostics};
use ovo_harness::tools::parse_tools_option;
use ovo_harness::{
    AgentSession, AgentSessionOptions, AgentSessionRuntime, CreatedSession, FactoryError,
    SessionFactory, SessionRequest,
};
use ovo_session::{SessionManager, SessionStore};
use ovo_tools::{ExecError, ExecEvent, ExecRequest, ExecRun, Executor, SandboxPolicy};

use crate::settings::project_trust;
use crate::{
    HostError, HostOptions, custom_session_dir, home_dir, load_startup_settings, package_dir,
};

type Report = Arc<dyn Fn(Diagnostic) + Send + Sync>;

struct TokioSpawn {
    startup: tokio::runtime::Handle,
}

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        // An active caller may have moved the session to another runtime.
        // Drop guards outside block_on may have no current handle.
        let current = tokio::runtime::Handle::try_current();
        current.as_ref().unwrap_or(&self.startup).spawn(task);
    }
}

/// The only process variables the HTTP proxy resolver reads.
const PROXY_ENV_KEYS: [&str; 8] = [
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
];

fn process_proxy_env() -> Vec<(String, OsString)> {
    PROXY_ENV_KEYS
        .iter()
        .filter_map(|key| std::env::var_os(key).map(|value| ((*key).to_owned(), value)))
        .collect()
}

/// `applyHttpProxySettings` (http-dispatcher.ts L45-L50) as a pure snapshot:
/// the setting's proxy fills `HTTP_PROXY`/`HTTPS_PROXY` only where the
/// process environment does not already set them. Unix environment bytes are
/// fallible here rather than a whole-process panic in `std::env::vars`.
fn proxy_env_snapshot(
    proxy: &str,
    process_env: &[(String, OsString)],
) -> Result<serde_json::Map<String, serde_json::Value>, HostError> {
    let mut snapshot = serde_json::Map::new();
    for (key, value) in process_env {
        let value = value
            .to_str()
            .ok_or_else(|| HostError::InvalidProxyEnvironment {
                variable: key.clone(),
            })?;
        snapshot.insert(key.clone(), serde_json::Value::from(value));
    }
    for key in ["HTTP_PROXY", "HTTPS_PROXY"] {
        if !snapshot.contains_key(key) {
            snapshot.insert(key.to_owned(), serde_json::Value::from(proxy));
        }
    }
    Ok(snapshot)
}

/// `buildSessionOptions` validation order: provider/model/api-key.
fn validate_selection(selection: &crate::ModelSelection) -> Result<(), HostError> {
    if selection.provider.is_some() && selection.pattern.is_none() {
        return Err(HostError::ProviderRequiresModel {
            provider: selection.provider.clone().unwrap_or_default(),
        });
    }
    if selection.api_key.is_some() && selection.pattern.is_none() {
        return Err(HostError::ApiKeyRequiresModel);
    }
    Ok(())
}

/// Mode controlling which host side effects [`build_auth_models`] may perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AuthPurpose {
    /// `ovo auth check --no-refresh`: read-only snapshot, in-memory catalog,
    /// zero file creation, zero locks, and zero `!command` execution.
    CheckReadOnly,
    /// `ovo auth check`: writable auth store for OAuth refresh, in-memory catalog.
    CheckRefresh,
    /// `ovo auth print-api-key` / `print-bearer-token`: writable auth store and
    /// offline-restored catalog store.
    Print,
    /// `ovo auth login` / `logout`: writable auth store, offline-restored catalog
    /// store, and remote catalog wrappers for post-login single-provider refresh.
    LoginLogout,
}

/// Model registry and credential store assembled for `ovo auth` commands.
pub struct AuthModels {
    /// Configured model registry.
    pub models: Arc<ovo_ai::models::Models>,
    /// Underlying credential store matching the requested [`AuthPurpose`].
    pub credentials: Arc<dyn ovo_ai::auth::store::CredentialStore>,
    /// Error encountered while loading `models.json`, if any.
    pub models_error: Option<String>,
}

impl std::fmt::Debug for AuthModels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthModels")
            .field("models_error", &self.models_error)
            .finish_non_exhaustive()
    }
}

struct NoopCommandRunner;

impl ovo_ai::auth::config_value::CommandRunner for NoopCommandRunner {
    fn run(
        &self,
        _command: &str,
    ) -> std::pin::Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        Box::pin(async { None })
    }
}

struct AuthOnlyChatApi;

impl ovo_ai::provider::ChatApi for AuthOnlyChatApi {
    fn stream(
        &self,
        model: &Model,
        _context: ovo_ai::transcript::TranscriptContext,
        _options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        let base = ovo_ai::types::message::AssistantMessage::empty(model, 0);
        ovo_ai::stream::AssistantStream::failed(base, "Auth-only model registry cannot stream")
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: ovo_ai::transcript::TranscriptContext,
        _options: ovo_ai::options::SimpleStreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        self.stream(model, context, ovo_ai::options::StreamOptions::default())
    }
}

fn auth_only_apis() -> std::collections::BTreeMap<String, Arc<dyn ovo_ai::provider::ChatApi>> {
    let api: Arc<dyn ovo_ai::provider::ChatApi> = Arc::new(AuthOnlyChatApi);
    [
        "anthropic-messages",
        "azure-openai-responses",
        "bedrock-converse-stream",
        "google-generative-ai",
        "google-interactions",
        "google-vertex",
        "mistral-conversations",
        "openai-codex-responses",
        "openai-completions",
        "openai-responses",
        "pi-messages",
    ]
    .into_iter()
    .map(|name| (name.to_owned(), Arc::clone(&api)))
    .collect()
}

fn build_http_client(
    startup_settings: &ovo_config::SettingsManager,
) -> Result<Arc<ovo_ai::http::client::HttpClient>, HostError> {
    let mut http_config = ovo_ai::http::client::HttpClientConfig::default();
    if let Some(proxy) = startup_settings.http_proxy() {
        let process_env = process_proxy_env();
        http_config.env = Some(proxy_env_snapshot(proxy.trim(), &process_env)?);
    }
    if let Ok(idle) = startup_settings.http_idle_timeout_ms() {
        http_config.idle_timeout = if idle == 0.0 {
            None
        } else {
            Some(std::time::Duration::from_millis(
                ovo_config::settings::json_number_as_u64(idle),
            ))
        };
    }
    Ok(Arc::new(ovo_ai::http::client::HttpClient::new(http_config)))
}

fn register_models_json_radius(
    models: &ovo_ai::models::Models,
    load: &ovo_config::models::ModelsLoad,
    http: &Arc<ovo_ai::http::client::HttpClient>,
    env: &Arc<dyn ovo_ai::auth::env::Env>,
) -> Result<(), HostError> {
    if load.error.is_some() {
        return Ok(());
    }
    for provider_id in load.config.providers() {
        let Some(config) = load.config.provider(provider_id) else {
            continue;
        };
        if config.oauth() != Some("radius") {
            continue;
        }
        let Some(base_url) = config.base_url().filter(|url| !url.trim().is_empty()) else {
            continue;
        };
        let trimmed = base_url.trim_end_matches('/');
        let gateway = trimmed.strip_suffix("/v1").unwrap_or(trimmed).to_owned();
        let mut radius_opts = ovo_ai::providers::RadiusOptions::default();
        radius_opts.id = Some(provider_id.to_owned());
        radius_opts.name = Some(config.name().unwrap_or(provider_id).to_owned());
        radius_opts.gateway = Some(gateway);
        models.set_provider(ovo_ai::providers::radius(http, env, radius_opts)?);
    }
    Ok(())
}

async fn restore_offline_catalogs(models: &ovo_ai::models::Models, early: &mut Vec<Diagnostic>) {
    let mut refresh = ovo_ai::models::ModelsRefreshOptions::default();
    refresh.allow_network = Some(false);
    let restore = models.refresh(refresh).await;
    let mut failed = restore.errors.into_iter().collect::<Vec<_>>();
    failed.sort_by(|left, right| left.0.cmp(&right.0));
    for (provider, error) in failed {
        early.push(Diagnostic::warning(format!(
            "Model catalog restore failed for {provider}: {error}"
        )));
    }
}

/// Build the model registry and credential store for `ovo auth` subcommands.
///
/// Loads global settings only (never untrusted project settings). Under
/// [`AuthPurpose::CheckReadOnly`] and [`AuthPurpose::LoginLogout`] this never
/// eagerly creates `auth.json` or lockfiles.
///
/// # Errors
/// Returns [`HostError`] if proxy configuration or provider assembly fails.
pub async fn build_auth_models(
    purpose: AuthPurpose,
    agent_dir: &ovo_config::AgentDir,
    working_dir: &Path,
    catalog_base_url: Option<String>,
) -> Result<AuthModels, HostError> {
    let mut options = HostOptions::new(
        working_dir.to_path_buf(),
        agent_dir.clone(),
        Arc::new(ovo_session::SystemSources),
    );
    options.catalog_base_url = catalog_base_url;
    let settings = ovo_config::SettingsManager::load(agent_dir, working_dir, false);
    let http = build_http_client(&settings)?;
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(ovo_ai::auth::env::ProcessEnv);
    let runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> = match purpose {
        AuthPurpose::CheckReadOnly => Arc::new(NoopCommandRunner),
        AuthPurpose::CheckRefresh | AuthPurpose::Print | AuthPurpose::LoginLogout => {
            Arc::<ovo_ai::auth::resolve::ProcessCommandRunner>::clone(&options.command_runner)
        }
    };
    let cache = Arc::new(ovo_ai::auth::config_value::CommandCache::default());
    let auth_store = Arc::new(ovo_config::AuthStore::new(&agent_dir.auth_path()));
    let credentials: Arc<dyn ovo_ai::auth::store::CredentialStore> = match purpose {
        AuthPurpose::CheckReadOnly => {
            Arc::new(ovo_harness::credentials::ReadOnlyAuthStoreCredentials::new(
                auth_store,
                Arc::clone(&env),
            ))
        }
        AuthPurpose::CheckRefresh | AuthPurpose::Print | AuthPurpose::LoginLogout => {
            Arc::new(ovo_harness::credentials::AuthStoreCredentials::new(
                auth_store,
                Arc::clone(&env),
                Arc::clone(&runner),
                Arc::clone(&cache),
            ))
        }
    };
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::clone(&env));
    create.file_exists = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.file_read = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.credentials = Some(Arc::clone(&credentials));
    create.models_store = Some(match purpose {
        AuthPurpose::CheckReadOnly | AuthPurpose::CheckRefresh => {
            Arc::new(ovo_ai::models::InMemoryModelsStore::default())
        }
        AuthPurpose::Print | AuthPurpose::LoginLogout => {
            Arc::new(ovo_harness::providers::FileModelsStore::new(
                ovo_config::CatalogStore::new(&agent_dir.models_store_path()),
            ))
        }
    });
    let models = ovo_ai::providers::builtin_models(create, &http)?;
    if matches!(purpose, AuthPurpose::Print | AuthPurpose::LoginLogout) {
        wrap_remote_catalogs(&models, &http, &options);
    }
    let load = ovo_config::ModelsConfig::load(&agent_dir.models_path());
    let models_error = load.error.as_ref().map(ToString::to_string);
    register_models_json_radius(&models, &load, &http, &env)?;
    let apis = auth_only_apis();
    let _diagnostics =
        ovo_harness::providers::compose_providers(&models, &load, &runner, &cache, &apis);
    if matches!(purpose, AuthPurpose::Print | AuthPurpose::LoginLogout)
        && agent_dir.models_store_path().exists()
    {
        let mut ignored = Vec::new();
        restore_offline_catalogs(&models, &mut ignored).await;
    }
    Ok(AuthModels {
        models,
        credentials,
        models_error,
    })
}

/// Build the model registry from the built-in providers over the auth.json
/// credential chain (runtime overrides → auth.json → models.json → env),
/// compose every models.json provider, plus host-registered providers.
/// Returns the startup diagnostics: the `models.json error: …` warning and
/// every composition error.
async fn build_models(
    options: &HostOptions,
    diagnostics: &mut Vec<Diagnostic>,
    startup_settings: &ovo_config::SettingsManager,
    early: &mut Vec<Diagnostic>,
) -> Result<
    (
        Arc<ovo_ai::models::Models>,
        Arc<ovo_ai::auth::store::RuntimeCredentials>,
    ),
    HostError,
> {
    let http = build_http_client(startup_settings)?;
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(ovo_ai::auth::env::ProcessEnv);
    let runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> =
        Arc::<ovo_ai::auth::resolve::ProcessCommandRunner>::clone(&options.command_runner);
    let cache = Arc::new(ovo_ai::auth::config_value::CommandCache::default());
    let auth_store = Arc::new(ovo_config::AuthStore::new(&options.agent_dir.auth_path()));
    // pi writes `auth.json` = `{}` at startup; the store creates it on first
    // locked access, so startup performs one regardless of later use. Its
    // failure is deliberately latent here for CLI parity: credential
    // resolution reports it when a lookup needs the store, while a runtime
    // API key can satisfy the selected model without that lookup.
    drop(auth_store.list());
    let stored = ovo_harness::credentials::AuthStoreCredentials::new(
        auth_store,
        Arc::clone(&env),
        Arc::clone(&runner),
        Arc::clone(&cache),
    );
    let runtime_credentials = Arc::new(ovo_ai::auth::store::RuntimeCredentials::new(Box::new(
        stored,
    )));
    let credentials: Arc<dyn ovo_ai::auth::store::CredentialStore> =
        Arc::<ovo_ai::auth::store::RuntimeCredentials>::clone(&runtime_credentials);
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::clone(&env));
    create.file_exists = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.file_read = Some(Arc::new(ovo_ai::auth::file_exists::ProcessFileExists));
    create.credentials = Some(credentials);
    let catalog_store = ovo_config::CatalogStore::new(&options.agent_dir.models_store_path());
    create.models_store = Some(Arc::new(ovo_harness::providers::FileModelsStore::new(
        catalog_store,
    )));
    let models = ovo_ai::providers::builtin_models(create, &http)?;
    if let Some(client) = &options.google_ai_ultra {
        let clock = host_clock(&options.sources);
        let provider = ovo_ai::providers::google_ai_ultra(&http, client.clone(), &clock)?;
        models.set_provider(Arc::new(provider));
    }
    wrap_remote_catalogs(&models, &http, options);

    for register in &options.providers {
        register(models.as_ref()).map_err(HostError::ProviderRegistration)?;
    }

    let load = ovo_config::ModelsConfig::load(&options.agent_dir.models_path());
    register_models_json_radius(&models, &load, &http, &env)?;
    for diagnostic in ovo_harness::providers::compose_providers(
        &models,
        &load,
        &runner,
        &cache,
        &std::collections::BTreeMap::new(),
    ) {
        diagnostics.push(diagnostic);
    }

    restore_offline_catalogs(&models, early).await;

    Ok((models, runtime_credentials))
}

fn host_clock(sources: &Arc<dyn ovo_session::Sources>) -> ovo_ai::auth::resolve::AuthClock {
    let sources = Arc::clone(sources);
    Arc::new(move || {
        #[expect(
            clippy::cast_precision_loss,
            reason = "epoch milliseconds stay below 2^53"
        )]
        {
            sources.now_ms() as f64
        }
    })
}

fn wrap_remote_catalogs(
    models: &ovo_ai::models::Models,
    http: &Arc<ovo_ai::http::client::HttpClient>,
    options: &HostOptions,
) {
    let clock = host_clock(&options.sources);
    let local_generated_at = ovo_ai::catalog::generated_at_ms();
    for provider in models.get_providers() {
        if provider.id() == "radius" {
            continue;
        }
        let mut remote_opts = ovo_ai::catalog::RemoteCatalogOptions::default();
        remote_opts.base_url.clone_from(&options.catalog_base_url);
        remote_opts.local_generated_at = local_generated_at;
        remote_opts.clock = Some(Arc::clone(&clock));
        let wrapped = if provider.id() == "openrouter" {
            ovo_ai::catalog::with_personalized_catalog(provider, http, remote_opts)
        } else {
            ovo_ai::catalog::with_remote_catalog(provider, http, remote_opts)
        };
        models.set_provider(wrapped);
    }
}

/// Force-refresh every configured dynamic model catalog for `agent_dir`
/// (`ovo update --models`).
///
/// # Errors
/// Returns [`HostError`] if proxy configuration or built-in catalog assembly fails.
pub async fn refresh_model_catalogs(
    agent_dir: &ovo_config::AgentDir,
    working_dir: &Path,
    catalog_base_url: Option<String>,
    signal: tokio_util::sync::CancellationToken,
) -> Result<ovo_ai::models::ModelsRefreshResult, HostError> {
    let mut options = HostOptions::new(
        working_dir.to_path_buf(),
        agent_dir.clone(),
        Arc::new(ovo_session::SystemSources),
    );
    options.catalog_base_url = catalog_base_url;
    let startup = load_startup_settings(agent_dir, working_dir, None)?;
    let mut diagnostics = Vec::new();
    let mut early = Vec::new();
    let (models, _credentials) =
        build_models(&options, &mut diagnostics, &startup.settings, &mut early).await?;
    let mut refresh = ovo_ai::models::ModelsRefreshOptions::default();
    refresh.allow_network = Some(true);
    refresh.force = Some(true);
    refresh.signal = Some(signal);
    Ok(models.refresh(refresh).await)
}

/// Resolve the model selection into `(explicit_model, thinking)`. An
/// explicit host thinking level (off included) wins over the pattern suffix,
/// which applies only when no explicit level was given.
async fn resolve_model(
    selection: &crate::ModelSelection,
    models: &Arc<ovo_ai::models::Models>,
    early: &mut Vec<Diagnostic>,
) -> Result<ResolvedModel, HostError> {
    let mut explicit_model = None;
    let mut thinking = selection.thinking;
    if let Some(pattern) = &selection.pattern {
        let resolved = ovo_harness::model::resolve_cli_model(
            models,
            selection.provider.as_deref(),
            pattern,
            selection.thinking,
            selection.api_key.is_some(),
        )
        .await?;
        if let Some(warning) = &resolved.warning {
            early.push(Diagnostic::warning(warning.clone()));
        }
        if thinking.is_none() {
            thinking = resolved.thinking_level;
        }
        explicit_model = Some(resolved.model);
    }
    Ok(ResolvedModel {
        model: explicit_model,
        thinking,
    })
}

enum SessionExecutor {
    Sandboxed {
        inner: Arc<dyn Executor>,
        policy: SandboxPolicy,
    },
    Invalid(ovo_config::settings::SettingsValueError),
    Unavailable,
}

impl SessionExecutor {
    fn authorize(&self, request: &mut ExecRequest) -> Result<&dyn Executor, ExecError> {
        match self {
            _ if request.signal.is_cancelled() => Err(ExecError::Aborted),
            Self::Invalid(error) => Err(ExecError::Backend(error.public_message().to_owned())),
            Self::Unavailable => Err(ExecError::SandboxUnavailable),
            Self::Sandboxed { inner, policy } => {
                request.policy.sandbox = Some(policy.clone());
                Ok(inner.as_ref())
            }
        }
    }
}

impl Executor for SessionExecutor {
    fn exec(&self, mut request: ExecRequest) -> ExecRun {
        match self.authorize(&mut request) {
            Ok(inner) => inner.exec(request),
            Err(error) => Box::pin(futures::stream::iter([ExecEvent::Exit(Err(error))])),
        }
    }

    fn open_stdio(
        &self,
        mut request: ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ExecError>> {
        match self.authorize(&mut request) {
            Ok(inner) => inner.open_stdio(request),
            Err(error) => Box::pin(async { Err(error) }),
        }
    }
}

fn sandbox_policy(cwd: &Path) -> std::io::Result<SandboxPolicy> {
    let temp = std::env::temp_dir();
    let mut policy = SandboxPolicy::default();
    for path in [
        cwd,
        &temp,
        #[cfg(unix)]
        Path::new("/tmp"),
    ] {
        let root = path.canonicalize()?;
        if root.parent().is_none() || !root.metadata()?.is_dir() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        if !policy.writable_roots.contains(&root) {
            policy.writable_roots.push(root);
        }
    }
    Ok(policy)
}

/// The host's `CreateAgentSessionRuntimeFactory`: everything downstream of
/// session selection is scoped to the session's own cwd, so a replacement
/// session rebuilds trust, settings, resources, and models for that cwd.
struct HostSessionFactory {
    options: HostOptions,
    executor: Arc<dyn Executor>,
    extensions: ovo_ext::RunnerBinding,
    startup: std::sync::Mutex<Option<StartupDiagnostics>>,
    process_trusted: bool,
    policy: ovo_config::settings::DefaultProjectTrust,
}

// Only the first build can report warnings before a terminal startup error.
// Replacements deliver diagnostics through the runtime's awaited rebind.
struct StartupDiagnostics {
    report: Report,
    settings: Vec<Diagnostic>,
}

impl StartupDiagnostics {
    fn finish(self, result: &Result<CreatedSession, HostError>, early: &mut Vec<Diagnostic>) {
        if result.is_ok() {
            early.extend(self.settings);
        } else {
            for warning in early.drain(..) {
                (self.report)(warning);
            }
        }
    }
}

impl SessionFactory for HostSessionFactory {
    fn create(
        &self,
        request: SessionRequest,
    ) -> BoxFuture<'_, Result<CreatedSession, FactoryError>> {
        Box::pin(async move {
            let startup = self
                .startup
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            let mut early = Vec::new();
            let result = Box::pin(self.build(request, &mut early)).await;
            if let Some(initial) = startup {
                initial.finish(&result, &mut early);
            }
            let mut created = result?;
            created.diagnostics.splice(..0, early);
            Ok(created)
        })
    }
}

fn effective_ui(options: &HostOptions) -> Arc<dyn ovo_ext::ExtensionUi> {
    if matches!(options.mode, ovo_ext::Mode::Print | ovo_ext::Mode::Json) {
        Arc::new(ovo_ext::NoopUi)
    } else {
        Arc::clone(&options.ui)
    }
}

async fn resolve_trusted(
    cwd: &Path,
    agent_dir: &ovo_config::AgentDir,
    trust_override: Option<bool>,
    policy: ovo_config::settings::DefaultProjectTrust,
    extensions: &ovo_ext::Runner,
    ui: Arc<dyn ovo_ext::TrustUi>,
) -> Result<(bool, Option<Diagnostic>), HostError> {
    let trust_store = ovo_config::TrustStore::new(agent_dir);
    let home = home_dir();
    if trust_override.is_none()
        && ovo_config::trust::has_trust_requiring_project_resources(cwd, &home)
    {
        match extensions
            .project_trust(&ovo_ext::ProjectTrustEvent {
                cwd: cwd.to_path_buf(),
                ui,
            })
            .await
        {
            Ok(ovo_ext::TrustDecision::Yes { remember }) => {
                if remember {
                    trust_store.set_if_undecided(cwd, true)?;
                }
                return Ok((true, None));
            }
            Ok(ovo_ext::TrustDecision::No { remember }) => {
                if remember {
                    trust_store.set_if_undecided(cwd, false)?;
                }
                return Ok((false, None));
            }
            Ok(ovo_ext::TrustDecision::Undecided) => {}
            Err(error) => return Ok((false, Some(Diagnostic::warning(error.to_string())))),
        }
    }
    let trusted = project_trust(cwd, trust_override, &trust_store, policy)?;
    Ok((trusted, None))
}

impl HostSessionFactory {
    async fn build(
        &self,
        request: SessionRequest,
        early: &mut Vec<Diagnostic>,
    ) -> Result<CreatedSession, HostError> {
        let selection = &self.options.model;
        let agent = &self.options.agent_dir;

        let (session_trusted, trust_diagnostic) = if request.cwd == self.options.working_dir {
            (self.process_trusted, None)
        } else {
            resolve_trusted(
                &request.cwd,
                agent,
                self.options.trust_override,
                self.policy,
                &self.extensions.current(),
                effective_ui(&self.options),
            )
            .await?
        };
        let mut settings = ovo_config::SettingsManager::load(agent, &request.cwd, session_trusted);
        let mut diagnostics = collect_settings_diagnostics(&mut settings);
        if let Some(diagnostic) = trust_diagnostic {
            diagnostics.push(diagnostic);
        }

        let resource_selection = &self.options.resources;
        let mut resource_options = ovo_harness::resources::ResourceOptions::new(
            &request.cwd,
            agent.path(),
            &home_dir(),
            session_trusted,
        );
        resource_options.no_context_files = resource_selection.no_context_files;
        resource_options
            .system_prompt
            .clone_from(&resource_selection.system_prompt);
        resource_options
            .append_system_prompt
            .clone_from(&resource_selection.append_system_prompt);
        resource_options
            .skill_paths
            .clone_from(&resource_selection.skill_paths);
        resource_options.no_skills = resource_selection.no_skills;
        resource_options
            .prompt_template_paths
            .clone_from(&resource_selection.prompt_template_paths);
        resource_options.no_prompt_templates = resource_selection.no_prompt_templates;
        let resource_loader =
            ovo_harness::resources::ResourceLoader::load(resource_options, &settings);

        validate_selection(selection)?;

        let (models, runtime_credentials) =
            build_models(&self.options, &mut diagnostics, &settings, early).await?;

        let resolved = resolve_model(selection, &models, early).await?;

        let patterns = selection
            .scope_patterns
            .clone()
            .or_else(|| settings.enabled_models());
        let scoped_models = if let Some(patterns) = patterns
            && !patterns.is_empty()
        {
            let available = models.get_available(None).await?;
            let scope = ovo_harness::model::resolve_model_scope(&patterns, &available);
            for diagnostic in scope.diagnostics {
                diagnostics.push(Diagnostic::warning(diagnostic.message));
            }
            scope.scoped_models
        } else {
            Vec::new()
        };

        let sandbox = settings.process_sandbox();
        #[cfg(windows)]
        diagnostics.push(Diagnostic::warning(if matches!(sandbox, Ok(false)) {
            "Process sandbox unavailable on Windows. Commands run unrestricted."
        } else {
            "Process sandbox unavailable on Windows. Commands are blocked."
        }));
        let executor: Arc<dyn Executor> = match sandbox {
            Ok(false) => Arc::clone(&self.executor),
            Err(error) => Arc::new(SessionExecutor::Invalid(error)),
            Ok(true) => Arc::new(match sandbox_policy(&request.cwd) {
                Ok(policy) if self.executor.accepts_sandbox_policy() => {
                    SessionExecutor::Sandboxed {
                        inner: Arc::clone(&self.executor),
                        policy,
                    }
                }
                _ => SessionExecutor::Unavailable,
            }),
        };
        let session = build_session(
            &self.options,
            request.cwd,
            RuntimeParts {
                executor,
                sources: &self.options.sources,
                models,
                resolved,
                manager: request.manager,
                settings,
                scoped_models,
                runtime_credentials: &runtime_credentials,
                resource_loader,
                agent,
                extensions: self.extensions.clone(),
                project_trusted: session_trusted,
            },
            early,
        )
        .await?;
        Ok(CreatedSession::new(session, diagnostics).with_credentials(runtime_credentials))
    }
}

/// The model and thinking level resolved from the host selection.
struct ResolvedModel {
    model: Option<Model>,
    thinking: Option<ModelThinkingLevel>,
}

/// The assembled pieces `build_session` consumes.
struct RuntimeParts<'a> {
    executor: Arc<dyn Executor>,
    sources: &'a Arc<dyn ovo_session::Sources>,
    models: Arc<ovo_ai::models::Models>,
    resolved: ResolvedModel,
    manager: SessionManager,
    settings: ovo_config::SettingsManager,
    scoped_models: Vec<ovo_harness::model::ScopedModel>,
    runtime_credentials: &'a Arc<ovo_ai::auth::store::RuntimeCredentials>,
    resource_loader: ovo_harness::resources::ResourceLoader,
    agent: &'a ovo_config::AgentDir,
    extensions: ovo_ext::RunnerBinding,
    project_trusted: bool,
}

fn create_session_error(error: ovo_harness::CreateError) -> HostError {
    // Initial model availability is part of session construction upstream,
    // but the typed model error is a startup failure of the host surface
    // (in particular an authentication-store failure), not an opaque string.
    if let ovo_harness::CreateError::Model(model) = error {
        return HostError::Model(model);
    }
    let message = match &error {
        ovo_harness::CreateError::Persist(write) => write.operator_detail(),
        other => other.to_string(),
    };
    HostError::CreateSession(message)
}

async fn build_session(
    host_options: &HostOptions,
    session_cwd: PathBuf,
    parts: RuntimeParts<'_>,
    early: &mut Vec<Diagnostic>,
) -> Result<AgentSession, HostError> {
    let RuntimeParts {
        executor,
        sources,
        models,
        resolved,
        manager,
        settings,
        scoped_models,
        runtime_credentials,
        resource_loader,
        agent,
        extensions,
        project_trusted,
    } = parts;
    let tools = parse_tools_option(
        host_options.tools.entries.clone(),
        host_options.tools.none,
        host_options.tools.no_builtin,
    )?;
    let startup = tokio::runtime::Handle::try_current()
        .map_err(|error| HostError::CreateSession(error.to_string()))?;
    let mut options = AgentSessionOptions::new(
        session_cwd,
        Arc::clone(&models),
        settings,
        executor,
        Arc::new(TokioSpawn { startup }),
        Arc::clone(sources),
        package_dir(),
    );
    options.model = resolved.model.clone();
    options.thinking_level = resolved.thinking;
    options.tools = tools;
    options.exclude_tools = host_options.tools.exclude.clone();
    options.scoped_models = scoped_models;
    options.home = home_dir();
    options.shell_bin_dir = Some(agent.path().join("bin"));

    if let Some(key) = &host_options.model.api_key
        && let Some(model) = &resolved.model
    {
        use secrecy::ExposeSecret as _;
        runtime_credentials
            .set_runtime_api_key(model.provider.as_str(), key.expose_secret())
            .await;
    }

    for warning in &resource_loader.resources().warnings {
        early.push(Diagnostic::warning(warning.clone()));
    }
    options.resource_loader = resource_loader;
    options.extensions = extensions;
    options.mode = host_options.mode;
    options.ui = effective_ui(host_options);
    options.project_trusted = project_trusted;

    AgentSession::new(options, manager)
        .await
        .map_err(create_session_error)
}

fn runtime_start_error(error: ovo_harness::RuntimeError) -> HostError {
    match error {
        ovo_harness::RuntimeError::MissingSessionCwd(missing) => missing.into(),
        ovo_harness::RuntimeError::Factory(factory) => match factory.downcast::<HostError>() {
            Ok(host) => *host,
            Err(factory) => HostError::Runtime(ovo_harness::RuntimeError::Factory(factory)),
        },
        other => HostError::Runtime(other),
    }
}

/// Start one session runtime from typed host options. Startup diagnostics go
/// to `report` in CLI order. After a replacement the binding consumes
/// [`AgentSessionRuntime::take_unreported_diagnostics`].
///
/// An idle session can move to another Tokio runtime. New operations spawn
/// on the runtime polling them. Cancelling a pending start still schedules
/// cleanup on the runtime that started the listeners; keep it running.
///
/// # Errors
/// Returns a typed [`HostError`] for trust, session selection, model, tool,
/// credential, or session-construction failures.
pub async fn start(
    options: HostOptions,
    executor: Arc<dyn Executor>,
    report: impl Fn(Diagnostic) + Send + Sync + 'static,
) -> Result<AgentSessionRuntime, HostError> {
    let report: Report = Arc::new(report);
    match start_inner(options, executor, Arc::clone(&report)).await {
        Ok(runtime) => Ok(runtime),
        Err(error) => {
            report(Diagnostic::error(error.to_string()));
            Err(error)
        }
    }
}

async fn start_inner(
    options: HostOptions,
    executor: Arc<dyn Executor>,
    report: Report,
) -> Result<AgentSessionRuntime, HostError> {
    let store = SessionStore::new(options.agent_dir.path(), Arc::clone(&options.sources));
    let cwd_string = options.working_dir.to_string_lossy().into_owned();

    let disabled: Vec<&str> = options
        .disabled_extensions
        .iter()
        .map(String::as_str)
        .collect();
    let mut extensions =
        ovo_ext::Runner::load_with_disabled(options.extensions.clone(), &disabled).await;
    let mut startup_diagnostics: Vec<Diagnostic> = extensions
        .diagnostics()
        .iter()
        .map(|error| Diagnostic::warning(error.to_string()))
        .collect();
    if let Err(errors) = extensions.resolve_flags(&options.extension_flags) {
        for diagnostic in startup_diagnostics {
            report(diagnostic);
        }
        return Err(HostError::ExtensionFlags(errors));
    }

    let bootstrap =
        ovo_config::SettingsManager::load(&options.agent_dir, &options.working_dir, false);
    let policy = bootstrap.default_project_trust();
    let (trusted, trust_diagnostic) = resolve_trusted(
        &options.working_dir,
        &options.agent_dir,
        options.trust_override,
        policy,
        &extensions,
        effective_ui(&options),
    )
    .await?;
    if let Some(diagnostic) = trust_diagnostic {
        startup_diagnostics.push(diagnostic);
    }
    let mut startup_settings =
        ovo_config::SettingsManager::load(&options.agent_dir, &options.working_dir, trusted);
    startup_diagnostics.extend(collect_settings_diagnostics(&mut startup_settings));

    let normalized_name = if let Some(raw) = &options.session.name {
        let trimmed = ovo_ai::text::js_trim(raw);
        if trimmed.is_empty() {
            return Err(HostError::SessionFlag(
                "--name requires a non-empty value".to_owned(),
            ));
        }
        Some(trimmed.to_owned())
    } else {
        None
    };

    let session_dir = custom_session_dir(
        options.session.directory.as_deref(),
        &startup_settings,
        &options.working_dir,
    );
    let (mut manager, selection_diagnostics) = crate::sessions::select_session(
        &options.session,
        &store,
        &cwd_string,
        session_dir.as_deref(),
        &options.sources,
    )?;
    startup_diagnostics.extend(selection_diagnostics);
    let session_cwd = manager.session().cwd();
    let cwd = if session_cwd == cwd_string {
        options.working_dir.clone()
    } else {
        PathBuf::from(session_cwd)
    };

    if let Err(missing) = ovo_session::assert_session_cwd_exists(&manager, &cwd_string) {
        return Err(missing.into());
    }
    if let Some(name) = normalized_name {
        manager
            .append(ovo_session::NewEntry::SessionInfo { name })
            .map_err(|error| HostError::CreateSession(error.to_string()))?;
    }

    let factory = Arc::new(HostSessionFactory {
        process_trusted: trusted,
        policy,
        options,
        executor,
        extensions: extensions.into(),
        startup: std::sync::Mutex::new(Some(StartupDiagnostics {
            report: Arc::clone(&report),
            settings: startup_diagnostics,
        })),
    });
    let request = SessionRequest::new(cwd, manager);
    let mut runtime = AgentSessionRuntime::start(store, factory, request)
        .await
        .map_err(runtime_start_error)?;

    for diagnostic in runtime.take_unreported_diagnostics() {
        report(diagnostic);
    }

    Ok(runtime)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_env_snapshot_fills_only_unset_proxy_variables() {
        let snapshot = proxy_env_snapshot(
            "http://proxy:8080",
            &[("HTTP_PROXY".to_owned(), OsString::from("http://process:1"))],
        )
        .expect("valid proxy environment");
        assert_eq!(
            snapshot
                .get("HTTP_PROXY")
                .and_then(serde_json::Value::as_str),
            Some("http://process:1")
        );
        assert_eq!(
            snapshot
                .get("HTTPS_PROXY")
                .and_then(serde_json::Value::as_str),
            Some("http://proxy:8080")
        );
        let empty = proxy_env_snapshot("http://proxy:8080", &[]).expect("empty proxy environment");
        assert_eq!(
            empty.get("HTTP_PROXY").and_then(serde_json::Value::as_str),
            Some("http://proxy:8080")
        );
    }
}
