//! API key and stored OAuth resolution.

#[cfg(all(unix, feature = "host"))]
use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
#[cfg(all(unix, feature = "host"))]
use std::sync::{Mutex, MutexGuard};

#[cfg(all(unix, feature = "host"))]
use rustix::process::Pid;

use crate::auth::env::{Env, env_get};
use crate::auth::types::{ApiKeyCredential, AuthResult, ModelAuth, OAuthCredential};

/// `ProcessCommandRunner` for `!command` values: `sh -c` on unix,
/// `cmd /C` on Windows, 10 s timeout like upstream.
///
/// Only exists with the `host` feature — without it there is no
/// default command runner and `!command` values resolve exactly as a
/// failed command does.
#[cfg(feature = "host")]
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ProcessCommandRunner {
    /// Shell program (`getShellConfig` is host-owned upstream; the
    /// host injects its choice here).
    pub shell: String,
    /// Args pattern: the command is appended as the final arg.
    pub args_prefix: Vec<String>,
    /// Timeout in ms (upstream `timeout: 10000`).
    pub timeout_ms: u64,
    #[cfg(unix)]
    groups: Arc<Mutex<Option<HashSet<Pid>>>>,
}

#[cfg(feature = "host")]
impl Default for ProcessCommandRunner {
    fn default() -> Self {
        Self {
            shell: String::from(if cfg!(windows) { "cmd" } else { "sh" }),
            args_prefix: if cfg!(windows) {
                vec![String::from("/C")]
            } else {
                vec![String::from("-c")]
            },
            timeout_ms: 10_000,
            #[cfg(unix)]
            groups: Arc::new(Mutex::new(Some(HashSet::new()))),
        }
    }
}

#[cfg(feature = "host")]
impl crate::auth::config_value::CommandRunner for ProcessCommandRunner {
    fn run(&self, command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        let shell = self.shell.clone();
        let args_prefix = self.args_prefix.clone();
        let timeout_ms = self.timeout_ms;
        let command = command.to_owned();
        Box::pin(async move {
            let args = args_prefix.iter().cloned().chain([command]);
            let mut cmd = tokio::process::Command::new(&shell);
            cmd.args(args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .kill_on_drop(true);
            #[cfg(unix)]
            let (child, mut group) = self.spawn(&mut cmd)?;
            #[cfg(not(unix))]
            let child = cmd.spawn().ok()?;
            let output = tokio::time::timeout(
                std::time::Duration::from_millis(timeout_ms),
                child.wait_with_output(),
            )
            .await;
            let output = output.ok()?.ok()?;
            #[cfg(unix)]
            {
                group.completed = true;
                drop(group);
            }
            if !output.status.success() {
                return None;
            }
            let value = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if value.is_empty() { None } else { Some(value) }
        })
    }
}

#[cfg(all(unix, feature = "host"))]
impl ProcessCommandRunner {
    fn groups(&self) -> MutexGuard<'_, Option<HashSet<Pid>>> {
        self.groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn spawn(
        &self,
        cmd: &mut tokio::process::Command,
    ) -> Option<(tokio::process::Child, CommandGroup<'_>)> {
        // Shutdown must see either no launch or the registered process group.
        let mut state = self.groups();
        let groups = state.as_mut()?;
        let child = cmd.process_group(0).spawn().ok()?;
        let id = Pid::from_raw(child.id()?.try_into().ok()?)?;
        groups.insert(id);
        drop(state);
        Some((
            child,
            CommandGroup {
                runner: self,
                id,
                completed: false,
            },
        ))
    }

    /// Close command admission and kill all owned groups without waiting for exit.
    /// This is idempotent and applies to all clones of this runner.
    pub fn shutdown(&self) {
        let mut state = self.groups();
        if let Some(groups) = state.take() {
            for id in groups {
                kill_group(id);
            }
        }
        drop(state);
    }
}

#[cfg(all(unix, feature = "host"))]
struct CommandGroup<'a> {
    runner: &'a ProcessCommandRunner,
    id: Pid,
    completed: bool,
}

#[cfg(all(unix, feature = "host"))]
impl Drop for CommandGroup<'_> {
    fn drop(&mut self) {
        if let Some(groups) = self.runner.groups().as_mut() {
            groups.remove(&self.id);
            if !self.completed {
                kill_group(self.id);
            }
        }
    }
}

#[cfg(all(unix, feature = "host"))]
fn kill_group(id: Pid) {
    // The group may have already exited while its output was being collected.
    rustix::process::kill_process_group(id, rustix::process::Signal::KILL).ok();
}

/// `getApiKeyEnvVars` for the M1 provider scope — the full table
/// lands in M5.
#[must_use]
pub fn api_key_env_vars(provider: &str) -> &'static [&'static str] {
    match provider {
        // ANTHROPIC_AUTH_TOKEN participates in env discovery but
        // `getEnvApiKey` skips it (it goes as Authorization: Bearer,
        // not x-api-key).
        "azure" => &["AZURE_OPENAI_API_KEY"],
        "anthropic" => &[
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_OAUTH_TOKEN",
            "ANTHROPIC_API_KEY",
        ],
        "openai" => &["OPENAI_API_KEY"],
        "google" => &["GEMINI_API_KEY"],
        "google-vertex" => &["GOOGLE_CLOUD_API_KEY"],
        "xai" => &["XAI_API_KEY"],
        "deepseek" => &["DEEPSEEK_API_KEY"],
        "mistral" => &["MISTRAL_API_KEY"],
        "groq" => &["GROQ_API_KEY"],
        "openrouter" => &["OPENROUTER_API_KEY"],
        _ => &[],
    }
}

/// `findEnvKeys` — env vars from the provider's list that are set.
#[must_use]
pub fn find_env_keys(provider: &str, env: &dyn Env) -> Vec<String> {
    api_key_env_vars(provider)
        .iter()
        .filter(|name| env_get(env, name).is_some())
        .map(|s| (*s).to_owned())
        .collect()
}

/// `getEnvApiKey` — first found env var; `anthropic` skips
/// `ANTHROPIC_AUTH_TOKEN` (it must not be passed as the API key).
#[must_use]
pub fn get_env_api_key(provider: &str, env: &dyn Env) -> Option<String> {
    let keys = find_env_keys(provider, env);
    if provider == "anthropic" {
        return keys
            .iter()
            .find(|k| k.as_str() != "ANTHROPIC_AUTH_TOKEN")
            .and_then(|k| env_get(env, k));
    }
    keys.first().and_then(|k| env_get(env, k))
}

/// `envApiKeyAuth` resolve step — a stored key wins; else the first
/// set env var in order; `None` = not configured.
#[must_use]
pub fn resolve_api_key_env(
    env_vars: &[&str],
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<AuthResult> {
    if let Some(key) = credential.and_then(|c| c.key.as_ref()) {
        return Some(AuthResult {
            auth: ModelAuth {
                api_key: Some(key.clone()),
                ..ModelAuth::default()
            },
            env: credential.and_then(|c| c.env.clone()),
            source: Some(String::from("stored credential")),
        });
    }
    for name in env_vars {
        if let Some(value) = env_get(env, name) {
            return Some(AuthResult {
                auth: ModelAuth {
                    api_key: Some(secrecy::SecretString::from(value)),
                    ..ModelAuth::default()
                },
                env: None,
                source: Some((*name).to_owned()),
            });
        }
    }
    None
}

/// `AuthResolutionOverrides`: `resolveProviderAuth`'s `overrides`.
#[derive(Clone, Debug, Default)]
pub struct AuthResolutionOverrides {
    /// Explicit request-level key — wins over stored/ambient.
    pub api_key: Option<secrecy::SecretString>,
    /// Provider env overlay merged over `Env`.
    pub env: Option<serde_json::Map<String, serde_json::Value>>,
    /// `overrides.signal` — aborted resolutions stop waiting.
    pub signal: Option<tokio_util::sync::CancellationToken>,
}

/// `ApiKeyAuth.resolve` hook.
///
/// A stored key wins, else ambient sources (env vars, custom
/// resolution). `envApiKeyAuth` builds the standard resolver;
/// providers with custom auth (faux, IAM, ADC) supply their own.
/// The input every `ApiKeyResolve` sees — upstream's
impl std::fmt::Debug for ApiKeyResolveInput<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyResolveInput")
            .field("credential", &self.credential)
            .finish_non_exhaustive()
    }
}

/// The input every `ApiKeyResolve` sees — upstream's
/// `(credential, env)` plus the caller's `AbortSignal` and the
/// auth context's `fileExists` (Vertex ADC resolution probes the
/// credentials file).
#[derive(Clone, Copy)]
pub struct ApiKeyResolveInput<'a> {
    /// The stored credential, when one exists.
    pub credential: Option<&'a ApiKeyCredential>,
    /// Ambient environment for key lookup.
    pub env: &'a dyn Env,
    /// `AuthContext.fileExists` — host-injected filesystem probe.
    pub file_exists: &'a dyn crate::auth::file_exists::FileExists,
    /// The caller's `AbortSignal` (linked refresh token, request
    /// signal, or a fresh token for checks).
    pub signal: &'a tokio_util::sync::CancellationToken,
}

/// `ApiKeyAuth.resolve` — async so callers can abort it.
pub type ApiKeyResolve = Arc<
    dyn for<'a> Fn(
            ApiKeyResolveInput<'a>,
        ) -> crate::provider::BoxFuture<'a, Result<Option<AuthResult>, String>>
        + Send
        + Sync,
>;

/// `ApiKeyAuth.check` — probe-only configured-ness.
///
/// Upstream's check never executes a `!command` and never resolves
/// values: a configured command reads as configured, a missing `$VAR`
/// reads as unconfigured, everything else defers to `inherited.check ??
/// inherited.resolve`. Returns the `source` string of upstream's
/// `{type, source}` (`type` is always `"api_key"` here).
pub type ApiKeyCheck = Arc<
    dyn for<'a> Fn(
            ApiKeyResolveInput<'a>,
        ) -> crate::provider::BoxFuture<'a, Result<Option<String>, String>>
        + Send
        + Sync,
>;

/// `ApiKeyAuth`-shaped provider hook (`name` + `resolve` + optional
/// `check`), the M1 subset of upstream's `ApiKeyAuth` (`login` is
/// app-side).
pub struct ApiKeyAuth {
    /// Display name ("Anthropic API key").
    pub name: String,
    /// `resolve` — ambient/stored resolution.
    pub resolve: ApiKeyResolve,
    /// `check` — probe-only configured-ness; absent for the builtin
    /// env auth exactly like upstream's `envApiKeyAuth`, present on
    /// models.json-composed auth.
    pub check: Option<ApiKeyCheck>,
}

impl Clone for ApiKeyAuth {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            resolve: Arc::clone(&self.resolve),
            check: self.check.clone(),
        }
    }
}

impl std::fmt::Debug for ApiKeyAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyAuth")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl ApiKeyAuth {
    /// `envApiKeyAuth(name, envVars)` — stored key → env vars in order.
    #[must_use]
    pub fn env_api_key(name: &str, env_vars: &[&str]) -> Self {
        let vars: Vec<String> = env_vars.iter().map(|s| (*s).to_owned()).collect();
        Self {
            name: name.to_owned(),
            check: None,
            resolve: Arc::new(move |input| {
                let vars = vars.clone();
                Box::pin(async move {
                    Ok(resolve_api_key_env(
                        &vars.iter().map(String::as_str).collect::<Vec<_>>(),
                        input.credential,
                        input.env,
                    ))
                })
            }),
        }
    }

    /// A custom resolver (faux's `resolve: async () => ({ auth: {} })`
    /// and friends).
    #[must_use]
    pub fn custom(name: &str, resolve: ApiKeyResolve) -> Self {
        Self {
            name: name.to_owned(),
            resolve,
            check: None,
        }
    }

    /// Attach a `check` hook (models.json composition).
    #[must_use]
    pub fn with_check(mut self, check: ApiKeyCheck) -> Self {
        self.check = Some(check);
        self
    }
}

/// The future `toAuth` returns.
pub type OauthToAuthFuture = Pin<Box<dyn Future<Output = ModelAuth> + Send>>;

/// `toAuth(credential)` — request auth from a valid credential.
pub type OauthToAuth = Arc<dyn Fn(&OAuthCredential) -> OauthToAuthFuture + Send + Sync>;

/// Stored `ChatGPT` OAuth handler for the Codex provider.
#[must_use]
pub fn openai_codex_oauth() -> OAuthAuth {
    OAuthAuth {
        name: "OpenAI (ChatGPT Plus/Pro)".into(),
        to_auth: Arc::new(|credential| {
            let access = credential.access.clone();
            Box::pin(async move {
                ModelAuth {
                    api_key: Some(access),
                    ..ModelAuth::default()
                }
            })
        }),
    }
}

/// Provider conversion of a valid stored OAuth credential into request auth.
pub struct OAuthAuth {
    /// Display name ("Anthropic (Claude Pro/Max)").
    pub name: String,
    /// `toAuth(credential)` — request auth from a valid credential.
    pub to_auth: OauthToAuth,
}

impl Clone for OAuthAuth {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            to_auth: Arc::clone(&self.to_auth),
        }
    }
}

impl std::fmt::Debug for OAuthAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthAuth")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[cfg(all(unix, feature = "host"))]
mod tests {
    use std::time::Duration;

    use super::ProcessCommandRunner;
    use crate::auth::config_value::CommandRunner as _;

    #[tokio::test]
    async fn shutdown_owns_command_groups() {
        let dir = tempfile::tempdir().expect("temp");
        let marker = dir.path().join("late");
        let owner = ProcessCommandRunner::default();
        let clone = owner.clone();
        let mut late = owner.clone();
        late.shell = "touch".into();
        late.args_prefix.clear();
        let launch = late.run(marker.to_str().expect("path"));

        let mut running = clone.run("exec sleep 60");
        assert!(futures::poll!(&mut running).is_pending());
        owner.shutdown();
        owner.shutdown();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(3), running)
                .await
                .expect("shutdown must stop an already spawned group"),
            None
        );
        assert_eq!(launch.await, None);
        assert!(!marker.exists());
        assert_eq!(clone.run("printf late").await, None);
        let independent = ProcessCommandRunner::default();
        assert_eq!(
            independent.run("printf independent").await.as_deref(),
            Some("independent")
        );
    }
}
