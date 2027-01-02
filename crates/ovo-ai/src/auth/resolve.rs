// Ported from earendil-works/pi packages/ai/src/auth/helpers.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/auth/resolve.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/auth/types.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/env-api-keys.ts (MIT).
//! API key and stored OAuth resolution.

#[cfg(all(unix, feature = "host"))]
use std::collections::HashSet;
#[cfg(feature = "host")]
use std::future::Future;
#[cfg(feature = "host")]
use std::pin::Pin;
use std::sync::Arc;
#[cfg(all(unix, feature = "host"))]
use std::sync::{Mutex, MutexGuard};

#[cfg(all(unix, feature = "host"))]
use rustix::process::Pid;

use crate::auth::env::{Env, env_get};
use crate::auth::types::{
    ApiKeyCredential, AuthError, AuthResult, Credential, GrantReservation, ModelAuth,
    OAuthCredential,
};
use crate::models_error::{ModelsError, ModelsErrorCode};

/// `ProcessCommandRunner` for `!command` values: `sh -c` on unix,
/// `cmd /C` on Windows, 10 s timeout like upstream.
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
    #[cfg(unix)]
    scoped: bool,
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
            #[cfg(unix)]
            scoped: false,
        }
    }
}

#[cfg(feature = "host")]
impl crate::auth::config_value::CommandRunner for ProcessCommandRunner {
    fn run(&self, command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        let mut cmd = tokio::process::Command::new(&self.shell);
        cmd.args(&self.args_prefix)
            .arg(command)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        Box::pin(async move {
            #[cfg(unix)]
            let output = self.output(&mut cmd);
            #[cfg(not(unix))]
            let output = async {
                let child = cmd.kill_on_drop(true).spawn().ok()?;
                let output = child.wait_with_output().await.ok()?;
                output.status.success().then_some(output.stdout)
            };
            let bytes =
                tokio::time::timeout(std::time::Duration::from_millis(self.timeout_ms), output)
                    .await
                    .ok()??;
            let value = String::from_utf8_lossy(&bytes).trim().to_owned();
            (!value.is_empty()).then_some(value)
        })
    }
}

#[cfg(all(unix, feature = "host"))]
impl ProcessCommandRunner {
    /// Own command groups through shell exit, including descendants that close stdout.
    /// Reject command output larger than 1 MiB without returning a partial value.
    /// The default runner leaves background work alone after a completed command.
    #[must_use]
    pub fn scoped() -> Self {
        Self {
            scoped: true,
            ..Self::default()
        }
    }

    fn groups(&self) -> MutexGuard<'_, Option<HashSet<Pid>>> {
        self.groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn spawn(&self, cmd: &mut tokio::process::Command) -> Option<(tokio::process::Child, Pid)> {
        let mut state = self.groups();
        let groups = state.as_mut()?;
        let child = cmd.process_group(0).spawn().ok()?;
        let id = Pid::from_raw(child.id()?.try_into().ok()?)?;
        groups.insert(id);
        drop(state);
        Some((child, id))
    }

    async fn output(&self, cmd: &mut tokio::process::Command) -> Option<Vec<u8>> {
        use rustix::process::{WaitId, WaitIdOptions, waitid};
        let (mut child, id) = self.spawn(cmd)?;
        let stdout = child.stdout.take()?;
        // Wait without reaping so the leader pins its group ID until retirement.
        // Either owner can finish first on cancellation. Keep the child alive for both.
        let child = Arc::new(child);
        let leader = Arc::clone(&child);
        let mut group = Some(CommandGroup {
            runner: self,
            id,
            completed: false,
        });
        let wait = tokio::task::spawn_blocking(move || {
            let status = rustix::io::retry_on_intr(|| {
                waitid(
                    WaitId::Pid(id),
                    WaitIdOptions::EXITED | WaitIdOptions::NOWAIT,
                )
            });
            drop(leader);
            status.map(|_| ())
        });
        let exit = async {
            wait.await.map_err(std::io::Error::other)??;
            if self.scoped {
                drop(group.take());
            }
            std::io::Result::Ok(())
        };
        let ((), bytes) = tokio::try_join!(exit, self.read_stdout(stdout)).ok()?;
        if let Some(mut group) = group {
            group.completed = true;
        }
        let status = Arc::into_inner(child)?.wait().await.ok()?;
        status.success().then_some(bytes)
    }

    async fn read_stdout(
        &self,
        mut stdout: tokio::process::ChildStdout,
    ) -> std::io::Result<Vec<u8>> {
        use tokio::io::{AsyncRead as _, ReadBuf};

        // pi's execSync rejects the entire command above its 1 MiB maxBuffer.
        const MAX_BUFFER: usize = 1024 * 1024;
        let mut bytes = Vec::new();
        let mut buffer = [0; 8192];
        loop {
            let mut chunk = ReadBuf::new(&mut buffer);
            std::future::poll_fn(|cx| Pin::new(&mut stdout).poll_read(cx, &mut chunk)).await?;
            if chunk.filled().is_empty() {
                return Ok(bytes);
            }
            if self.scoped && bytes.len() + chunk.filled().len() > MAX_BUFFER {
                return Err(std::io::ErrorKind::FileTooLarge.into());
            }
            bytes.extend_from_slice(chunk.filled());
        }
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
    api_key_env_vars(provider)
        .iter()
        .copied()
        .filter(|&name| name != "ANTHROPIC_AUTH_TOKEN")
        .find_map(|name| env_get(env, name))
}

/// `envApiKeyAuth` resolve step — a stored key wins; else the first
/// set env var in order; `None` = not configured.
#[must_use]
pub fn resolve_api_key_env(
    env_vars: &[&str],
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<AuthResult> {
    resolve_api_key_names(env_vars.iter().copied(), credential, env)
}

fn resolve_api_key_names<'a>(
    env_vars: impl Iterator<Item = &'a str>,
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
                source: Some(name.to_owned()),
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
    /// `minOAuthValidityMs` — require this much remaining OAuth-token
    /// validity; the five-minute floor applies either way. The explicit
    /// minimum is enforced again after a rotation.
    pub min_oauth_validity_ms: Option<u64>,
}

/// `Date.now()` for OAuth expiry decisions: Unix epoch ms as a JS `number`.
///
/// Production wiring uses the wall clock; tests inject exact
/// millisecond instants so the five-minute refresh window boundary is
/// reproducible.
pub type AuthClock = Arc<dyn Fn() -> f64 + Send + Sync>;

/// The wall clock as an [`AuthClock`].
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "milliseconds since the epoch stay below 2^53"
)]
pub fn system_clock() -> AuthClock {
    Arc::new(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_millis() as f64)
    })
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

/// `ApiKeyAuth.login` — interactive setup returning an API-key credential.
pub type ApiKeyLogin = Arc<
    dyn Fn(
            Arc<dyn crate::auth::types::AuthInteraction>,
        ) -> crate::provider::BoxFuture<'static, Result<ApiKeyCredential, ModelsError>>
        + Send
        + Sync,
>;

/// `ApiKeyAuth`-shaped provider hook (`name` + `resolve` + optional
/// `check`/`login`).
pub struct ApiKeyAuth {
    /// Display name ("Anthropic API key").
    pub name: String,
    /// `resolve` — ambient/stored resolution.
    pub resolve: ApiKeyResolve,
    /// `check` — probe-only configured-ness; absent for the builtin
    /// env auth exactly like upstream's `envApiKeyAuth`, present on
    /// models.json-composed auth.
    pub check: Option<ApiKeyCheck>,
    /// `login` — optional interactive setup.
    pub login: Option<ApiKeyLogin>,
}

impl Clone for ApiKeyAuth {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            resolve: Arc::clone(&self.resolve),
            check: self.check.clone(),
            login: self.login.clone(),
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

async fn prompt_secret_key(
    prompt_message: String,
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> Result<ApiKeyCredential, ModelsError> {
    let signal = interaction.signal();
    if signal.is_cancelled() {
        return Err(ModelsError::new(
            ModelsErrorCode::Auth,
            "This operation was aborted",
        ));
    }
    let key = interaction
        .prompt(crate::auth::types::AuthPrompt {
            kind: crate::auth::types::AuthPromptKind::Secret {
                message: prompt_message,
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    if signal.is_cancelled() {
        return Err(ModelsError::new(
            ModelsErrorCode::Auth,
            "This operation was aborted",
        ));
    }
    Ok(ApiKeyCredential {
        key: Some(secrecy::SecretString::from(key)),
        env: None,
    })
}

impl ApiKeyAuth {
    /// Standard interactive secret-key prompt used by `envApiKeyAuth`,
    /// Anthropic's API-key login, and custom `models.json` providers.
    #[must_use]
    pub fn secret_key_login(name: &str) -> ApiKeyLogin {
        let prompt_message = format!("Enter {name}");
        Arc::new(move |interaction| {
            Box::pin(prompt_secret_key(prompt_message.clone(), interaction))
        })
    }

    /// `envApiKeyAuth(name, envVars)` — resolve the stored key or first set
    /// variable synchronously when the resolver is called.
    #[must_use]
    pub fn env_api_key(name: &str, env_vars: &[&str]) -> Self {
        let vars: Vec<String> = env_vars.iter().map(|s| (*s).to_owned()).collect();
        Self {
            name: name.to_owned(),
            check: None,
            login: Some(Self::secret_key_login(name)),
            resolve: Arc::new(move |input| {
                let result = resolve_api_key_names(
                    vars.iter().map(String::as_str),
                    input.credential,
                    input.env,
                );
                Box::pin(std::future::ready(Ok(result)))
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
            login: None,
        }
    }

    /// Attach a `check` hook (models.json composition).
    #[must_use]
    pub fn with_check(mut self, check: ApiKeyCheck) -> Self {
        self.check = Some(check);
        self
    }

    /// Attach an interactive `login` hook.
    #[must_use]
    pub fn with_login(mut self, login: ApiKeyLogin) -> Self {
        self.login = Some(login);
        self
    }
}

/// The future `toAuth` returns.
pub type OauthToAuthFuture = crate::provider::BoxFuture<'static, Result<ModelAuth, ModelsError>>;

/// `toAuth(credential)` — side-effect-free derivation of request auth
/// from a valid credential.
pub type OauthToAuth = Arc<dyn Fn(&OAuthCredential) -> OauthToAuthFuture + Send + Sync>;

/// `login(interaction, options)` — interactive OAuth sign-in flow.
pub type OauthLogin = Arc<
    dyn Fn(
            Arc<dyn crate::auth::types::AuthInteraction>,
            crate::auth::types::LoginOptions,
        ) -> crate::provider::BoxFuture<'static, Result<OAuthCredential, ModelsError>>
        + Send
        + Sync,
>;

/// `refresh(credential, signal)` — exchange the refresh token.
///
/// The provider may rotate the token, so a failure loses the login;
/// `signal` is the fifteen-second exchange deadline, never the
/// caller's cancellation.
pub type OauthRefresh = Arc<
    dyn Fn(
            OAuthCredential,
            tokio_util::sync::CancellationToken,
        ) -> crate::provider::BoxFuture<'static, Result<OAuthCredential, ModelsError>>
        + Send
        + Sync,
>;

/// `DEFAULT_OAUTH_MINIMUM_VALIDITY_MS` — upstream's five-minute
/// refresh window.
pub const OAUTH_MINIMUM_VALIDITY_MS: u64 = 5 * 60 * 1000;

/// `DEFAULT_OAUTH_REFRESH_TIMEOUT_MS` — the fifteen-second exchange
/// deadline.
pub const OAUTH_REFRESH_TIMEOUT_MS: u64 = 15_000;

fn aborted_error() -> AuthError {
    AuthError::models(ModelsErrorCode::Auth, "This operation was aborted")
}

/// A single locked recheck and exchange, owned by the resolver. The
/// store supplies the dispatch barrier; it never classifies provider errors.
pub(super) struct OAuthRotation {
    refresh: OauthRefresh,
    caller: tokio_util::sync::CancellationToken,
    needs_refresh: Arc<dyn Fn(&OAuthCredential) -> bool + Send + Sync>,
    rejected: tokio::sync::oneshot::Sender<RotationFailure>,
}

enum RotationFailure {
    Exchange,
    Pending,
}

impl OAuthRotation {
    /// Recheck under the writer lock. Only a stale grant reaches `reserve`.
    /// Return `Pending` for an unresolved prior attempt. Once reserved, a
    /// failure or crash must leave that generation unavailable for replay.
    ///
    /// # Errors
    /// Returns a rejection without a write on abort, reservation or exchange failure.
    pub(super) async fn run(
        self,
        current: Option<Credential>,
        reserve: impl FnOnce(&OAuthCredential) -> Result<GrantReservation, AuthError>,
    ) -> Result<Option<Credential>, AuthError> {
        if self.caller.is_cancelled() {
            return Err(aborted_error());
        }
        let Some(Credential::OAuth(current)) = current else {
            return Ok(None);
        };
        if !(self.needs_refresh)(&current) {
            return Ok(None);
        }
        if reserve(&current)? == GrantReservation::Pending {
            return Err(self.reject(RotationFailure::Pending));
        }
        // Bound the exchange even for handlers that ignore their signal.
        // Once it succeeds, persistence must not race the exchange deadline.
        let timeout = tokio_util::sync::CancellationToken::new();
        let mut extra = current.extra.clone();
        let exchange = (self.refresh)(current, timeout.clone());
        let limit = std::time::Duration::from_millis(OAUTH_REFRESH_TIMEOUT_MS);
        let Ok(Ok(mut refreshed)) = tokio::time::timeout(limit, exchange).await else {
            timeout.cancel();
            return Err(self.reject(RotationFailure::Exchange));
        };
        extra.extend(refreshed.extra);
        refreshed.extra = extra;
        Ok(Some(Credential::OAuth(refreshed)))
    }

    fn reject(self, failure: RotationFailure) -> AuthError {
        // Only this callback can report an exchange failure. Never trust a
        // store's error code, message or source as evidence of its origin.
        drop(self.rejected.send(failure));
        AuthError::models(ModelsErrorCode::Oauth, "OAuth refresh failed")
    }
}

/// `refreshStoredOAuthCredential` — refresh a stored OAuth credential
/// under the credential-store lock and persist the result before the
/// lock is released. `needs_refresh` is re-checked under the lock, so
/// concurrent callers and processes refresh only once.
///
/// `signal` cancels only the wait. Once a refresh starts, the provider
/// may already have rotated the refresh token, so the exchange and its
/// persistence ignore the caller's signal and are bounded only by the
/// fifteen-second timeout — the whole operation runs in a detached
/// task so a cancelled or dropped waiter cannot interrupt the write.
///
/// Resolves with the stored OAuth credential after the operation, or
/// `None` when the provider no longer has an OAuth credential.
pub(crate) async fn refresh_stored_oauth_credential(
    credentials: Arc<dyn crate::auth::store::CredentialStore>,
    provider_id: &str,
    oauth: &OAuthAuth,
    needs_refresh: Arc<dyn Fn(&OAuthCredential) -> bool + Send + Sync>,
    signal: &tokio_util::sync::CancellationToken,
) -> Result<Option<OAuthCredential>, AuthError> {
    let provider_owned = provider_id.to_owned();
    let (rejected, mut failure) = tokio::sync::oneshot::channel();
    // Dropping the resolution while it is queued is cancellation too.
    // After callback entry this token no longer controls the exchange.
    let caller = signal.child_token();
    let _cancel_wait = caller.clone().drop_guard();
    let rotation = OAuthRotation {
        refresh: Arc::clone(&oauth.refresh),
        caller,
        needs_refresh,
        rejected,
    };
    let mutation = crate::auth::store::CredentialMutation::rotation(rotation);
    let task = tokio::spawn(async move { credentials.mutate(&provider_owned, mutation).await });
    let post = tokio::select! {
        biased;
        () = signal.cancelled() => return Err(aborted_error()),
        joined = task => match joined {
            Ok(result) => result.map_err(|_| match failure.try_recv() {
                Ok(RotationFailure::Exchange) => AuthError::models(
                    ModelsErrorCode::Oauth, format!("OAuth refresh failed for {provider_id}")),
                Ok(RotationFailure::Pending) => AuthError::models(
                    ModelsErrorCode::Oauth, format!("OAuth refresh outcome unknown for {provider_id}; log in again")),
                Err(_) => ModelsError::credential_write_failed(provider_id).into(),
            })?,
            Err(_) => return Err(AuthError::models(
                ModelsErrorCode::Auth,
                format!("OAuth refresh task failed for {provider_id}"),
            )),
        },
    };
    Ok(match post {
        Some(Credential::OAuth(credential)) => Some(credential),
        _ => None,
    })
}

/// `resolveStoredOAuth` — double-checked refresh: a token with at most
/// five minutes (or the caller's larger minimum) of remaining
/// validity is exchanged under the store lock; the explicit minimum is
/// enforced again after the rotation.
pub(crate) async fn resolve_stored_oauth(
    credentials: Arc<dyn crate::auth::store::CredentialStore>,
    provider_id: &str,
    oauth: &OAuthAuth,
    stored: &OAuthCredential,
    signal: &tokio_util::sync::CancellationToken,
    min_oauth_validity_ms: Option<u64>,
    clock: &AuthClock,
) -> Result<Option<AuthResult>, AuthError> {
    let minimum_validity_ms = u64::max(
        OAUTH_MINIMUM_VALIDITY_MS,
        min_oauth_validity_ms.unwrap_or_default(),
    );
    let expires_soon: Arc<dyn Fn(&OAuthCredential) -> bool + Send + Sync> = {
        let clock = Arc::clone(clock);
        Arc::new(move |credential: &OAuthCredential| {
            clock() + minimum_validity_ms as f64 >= credential.expires
        })
    };
    let mut credential = stored.clone();
    if (expires_soon)(&credential) {
        let Some(post) =
            refresh_stored_oauth_credential(credentials, provider_id, oauth, expires_soon, signal)
                .await?
        else {
            return Ok(None);
        };
        credential = post;
        // The normal five-minute window triggers a refresh but does not
        // impose a provider contract. Explicit callers (bearer-token
        // export) require the requested minimum after the rotation.
        if min_oauth_validity_ms.is_some()
            && clock() + minimum_validity_ms as f64 >= credential.expires
        {
            return Err(AuthError::models(
                ModelsErrorCode::Oauth,
                format!("OAuth refresh returned a token that expires too soon for {provider_id}"),
            ));
        }
    }
    let Ok(auth) = (oauth.to_auth)(&credential).await else {
        return Err(AuthError::models(
            ModelsErrorCode::Oauth,
            format!("OAuth auth derivation failed for {provider_id}"),
        ));
    };
    Ok(Some(AuthResult {
        auth,
        env: None,
        source: Some(String::from("OAuth")),
    }))
}

/// Stored `ChatGPT` OAuth handler used by the built-in `openai-codex` provider.
/// Configure a custom Codex provider with only this handler for the same behavior.
///
/// Under that setup every `Models::get_auth` call reads the current stored
/// credential and refreshes it through [`crate::auth::oauth::refresh_access_token_for_url`]
/// when it has five minutes or less of remaining validity; the rotation is
/// persisted under the credential-store lock before the new token is used.
/// `Models::check_auth` reports stored OAuth presence only, without the
/// freshness rule. When the provider also has an API-key auth method, an
/// explicit key resolves before the store is read. This handler performs no
/// login.
#[cfg(feature = "http")]
#[must_use]
pub fn openai_codex_oauth(
    http: &Arc<crate::http::client::HttpClient>,
    clock: &AuthClock,
) -> OAuthAuth {
    crate::auth::oauth::openai_codex_oauth(http, clock)
}

/// Provider conversion of a valid stored OAuth credential into request auth.
pub struct OAuthAuth {
    /// Display name ("Anthropic (Claude Pro/Max)").
    pub name: String,
    /// Whether access through this method is backed by a provider subscription.
    pub is_subscription: bool,
    /// Optional selector label for the OAuth login option.
    pub login_label: Option<String>,
    /// Optional confirmation label shown after successful login.
    pub signed_in_label: Option<String>,
    /// Optional interactive login flow.
    pub login: Option<OauthLogin>,
    /// `toAuth(credential)` — request auth from a valid credential.
    pub to_auth: OauthToAuth,
    /// `refresh(credential, signal)` — the refresh-token exchange.
    pub refresh: OauthRefresh,
}

impl Clone for OAuthAuth {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            is_subscription: self.is_subscription,
            login_label: self.login_label.clone(),
            signed_in_label: self.signed_in_label.clone(),
            login: self.login.clone(),
            to_auth: Arc::clone(&self.to_auth),
            refresh: Arc::clone(&self.refresh),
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
mod env_tests {
    use std::sync::Mutex;

    use super::*;
    use crate::auth::file_exists::MapFileExists;

    #[derive(Debug, Default)]
    struct Probe(Mutex<Vec<String>>);

    impl Env for Probe {
        fn get(&self, name: &str) -> Option<String> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(name.to_owned());
            Some(name.to_owned())
        }
    }

    #[test]
    fn get_env_api_key_reads_only_the_first_eligible_key_once() {
        for (provider, key) in [
            ("anthropic", "ANTHROPIC_OAUTH_TOKEN"),
            ("google", "GEMINI_API_KEY"),
        ] {
            let env = Probe::default();
            assert_eq!(get_env_api_key(provider, &env).as_deref(), Some(key));
            assert_eq!(
                *env.0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                [key]
            );
        }
    }

    #[test]
    fn env_api_key_resolves_before_polling() {
        let env = Probe::default();
        let auth = ApiKeyAuth::env_api_key("test", &["FIRST", "SECOND"]);
        let input = ApiKeyResolveInput {
            credential: None,
            env: &env,
            file_exists: &MapFileExists::default(),
            signal: &tokio_util::sync::CancellationToken::new(),
        };
        let result = (auth.resolve)(input);
        assert_eq!(
            *env.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            ["FIRST"]
        );
        drop(result);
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
        let owner = ProcessCommandRunner::scoped();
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
        let scoped = ProcessCommandRunner::scoped();
        for (size, expected) in [(1_048_576, Some(1_048_576)), (1_048_577, None)] {
            let command = format!("head -c {size} /dev/zero");
            assert_eq!(scoped.run(&command).await.map(|s| s.len()), expected);
            assert_eq!(independent.run(&command).await.map(|s| s.len()), Some(size));
        }
        for end in [
            End::Cancel,
            End::Timeout,
            End::Success,
            End::Failure,
            End::Overflow,
        ] {
            tokio::time::timeout(Duration::from_secs(5), descendant(end))
                .await
                .expect("command stalled");
        }
    }

    enum End {
        Cancel,
        Timeout,
        Success,
        Failure,
        Overflow,
    }

    async fn descendant(end: End) {
        use std::fs::OpenOptions;

        use tokio::process::Command;

        let dir = tempfile::tempdir().expect("temp");
        let gate = dir.path().join("gate");
        assert!(
            Command::new("mkfifo")
                .arg(&gate)
                .status()
                .await
                .expect("fifo")
                .success()
        );
        // Holding the writer until after the assertion also releases any survivor on panic.
        let _release = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&gate)
            .expect("gate");
        let mut owner = ProcessCommandRunner::scoped();
        let tail = match end {
            End::Timeout => {
                owner.timeout_ms = 1000;
                "wait"
            }
            End::Cancel => "wait",
            End::Overflow => "head -c 1048577 /dev/zero; wait",
            End::Success => "printf value",
            End::Failure => "exit 1",
        };
        owner.args_prefix.push(format!(
            "cd \"$0\" || exit 1; exec 3<gate; (read line <&3) >/dev/null & echo $$ $! > ids; mv ids ready; {tail}"
        ));
        let mut running = owner.run(dir.path().to_str().expect("path"));
        let ready = dir.path().join("ready");
        if matches!(end, End::Cancel) {
            while !ready.exists() {
                assert!(futures::poll!(&mut running).is_pending());
                tokio::task::yield_now().await;
            }
            drop(running);
        } else {
            let expected = matches!(end, End::Success).then_some("value");
            assert_eq!(running.await.as_deref(), expected);
        }
        let ids = std::fs::read_to_string(ready).expect("launched reader");
        let (group, reader) = ids.trim().split_once(' ').expect("process ids");
        loop {
            let ps = Command::new("ps")
                .args(["-eo", "pid,pgid,stat"])
                .output()
                .await
                .expect("ps");
            assert!(ps.status.success());
            if !String::from_utf8_lossy(&ps.stdout).lines().any(|line| {
                let mut fields = line.split_whitespace();
                fields.next() == Some(reader)
                    && fields.next() == Some(group)
                    && !fields.next().expect("status").starts_with('Z')
            }) {
                break;
            }
        }
    }
}
