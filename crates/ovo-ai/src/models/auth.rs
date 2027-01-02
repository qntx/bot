// Ported from earendil-works/pi packages/ai/src/auth/resolve.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
//! `Models` auth — credential resolution and login/logout.

use std::sync::Arc;

use futures::TryStreamExt as _;
use tokio_util::sync::CancellationToken;

use super::dispatch::model_base_url;
use super::registry::{Models, merge_headers};
use crate::auth::env::OverlayEnv;
use crate::auth::resolve::{ApiKeyResolveInput, AuthResolutionOverrides};
use crate::auth::types::{ApiKeyCredential, AuthResult, Credential};
use crate::http::headers::ProviderHeaders;
use crate::identity::{ClientIdentity, merge_client_identity};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::options::{ProviderEnv, RequestOptions};
use crate::provider::{Provider, model_ids};
use crate::types::model::AnyModel;
use crate::types::model::Model;

/// `AuthType` — `"api_key"` | `"oauth"` like upstream's auth
/// resolution kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AuthType {
    /// API key auth.
    ApiKey,
    /// OAuth auth.
    OAuth,
}
impl AuthType {
    /// Upstream's `type` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        }
    }
}
/// `AuthCheck` — provider auth availability without refreshing OAuth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthCheck {
    /// `source` — `"ANTHROPIC_API_KEY"`, `"OAuth"`, etc.
    pub source: Option<String>,
    /// `type` — `"api_key"` | `"oauth"`.
    pub kind: AuthType,
}
/// `ProviderOrModel` — `getAuth` accepts either.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProviderOrModel<'a> {
    /// Provider id.
    Id(&'a str),
    /// Any model (chat/image/classifier).
    Model(&'a AnyModel),
}
/// The `ProviderRequestOptions` fields assembled by `apply_auth`.
#[derive(Clone, Default)]
pub struct RequestParts {
    /// `apiKey` — `Debug` redacts it.
    pub api_key: Option<secrecy::SecretString>,
    /// `headers` — fully merged.
    pub headers: Option<ProviderHeaders>,
    /// `env` — resolution env over request env.
    pub env: Option<serde_json::Map<String, serde_json::Value>>,
    /// `identity` — merged client identity.
    pub identity: Option<ClientIdentity>,
}
impl std::fmt::Debug for RequestParts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestParts")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "headers",
                &self.headers.as_ref().map(|h| h.keys().collect::<Vec<_>>()),
            )
            .finish_non_exhaustive()
    }
}
fn overrides_for(options: Option<&RequestOptions>) -> AuthResolutionOverrides {
    AuthResolutionOverrides {
        api_key: options.and_then(|o| o.api_key.clone()),
        env: options.and_then(|o| o.env.clone()),
        signal: options.and_then(|o| o.signal.clone()),
        min_oauth_validity_ms: None,
    }
}

impl Models {
    pub(super) async fn read_credential(
        &self,
        provider: &dyn Provider,
    ) -> Result<Option<Credential>, ModelsError> {
        let id = provider.id();
        self.registry.credentials.read(id).await.map_err(|error| {
            let message = format!("Credential store read failed for {id}");
            // OAuth store errors can contain token and account data. Preserve pi's
            // cause detail for API-key providers.
            if provider.auth().oauth.is_some() {
                ModelsError::new(ModelsErrorCode::Auth, message)
            } else {
                ModelsError::with_cause(ModelsErrorCode::Auth, message, &error.to_string())
            }
        })
    }

    /// `getAuth(providerId | model, overrides)` — explicit option →
    /// stored credential → ambient; `model.headers` merges over the
    /// resolved auth headers for model inputs.
    ///
    /// # Errors
    /// [`ModelsError`] for store, OAuth refresh or auth derivation failures.
    pub async fn get_auth(
        &self,
        provider_or_model: ProviderOrModel<'_>,
        overrides: &AuthResolutionOverrides,
    ) -> Result<Option<AuthResult>, ModelsError> {
        let provider_id = match provider_or_model {
            ProviderOrModel::Id(id) => id,
            ProviderOrModel::Model(model) => model_ids(model).0,
        };
        let Some(provider) = self.get_provider(provider_id) else {
            return Ok(None);
        };
        self.auth_for(provider.as_ref(), provider_or_model, overrides)
            .await
    }

    async fn auth_for(
        &self,
        provider: &dyn Provider,
        provider_or_model: ProviderOrModel<'_>,
        overrides: &AuthResolutionOverrides,
    ) -> Result<Option<AuthResult>, ModelsError> {
        let fresh = CancellationToken::new();
        let signal = overrides.signal.as_ref().unwrap_or(&fresh);
        let result = self
            .resolve_provider_auth(provider, overrides, signal)
            .await?;
        // `model.headers` merges over the resolved auth headers for
        // any model that carries them (Chat/Image/Classifier).
        let model_headers = match provider_or_model {
            ProviderOrModel::Model(model) => model.headers(),
            ProviderOrModel::Id(_) => None,
        };
        Ok(match (result, model_headers) {
            (Some(mut result), Some(headers)) => {
                result.auth.headers = merge_headers(result.auth.headers.as_ref(), Some(headers));
                Some(result)
            }
            (result, _) => result,
        })
    }
    /// `resolveProviderAuth` — explicit `apiKey` → stored credential →
    /// ambient `auth.apiKey.resolve`. Stored OAuth resolves through
    /// [`crate::auth::resolve::resolve_stored_oauth`]: a token inside
    /// the refresh window rotates under the store lock before `to_auth`
    /// derives request auth. The whole resolution races the caller's
    /// signal like upstream's `raceWithAbortSignal`.
    async fn resolve_provider_auth(
        &self,
        provider: &dyn Provider,
        overrides: &AuthResolutionOverrides,
        signal: &CancellationToken,
    ) -> Result<Option<AuthResult>, ModelsError> {
        let inner = async {
            let mut credential = if let Some(key) = &overrides.api_key
                && provider.auth().api_key.is_some()
            {
                Some(Credential::ApiKey(ApiKeyCredential {
                    key: Some(key.clone()),
                    env: None,
                }))
            } else {
                self.read_credential(provider).await?
            };
            if let Some(Credential::ApiKey(key)) = &mut credential
                && let Some(env) = &overrides.env
            {
                key.env.get_or_insert_default().extend(env.clone());
            }
            self.resolve_with_stored(
                provider,
                credential.as_ref(),
                overrides.env.as_ref(),
                overrides.min_oauth_validity_ms,
                signal,
            )
            .await
        };
        tokio::select! {
            biased;
            () = signal.cancelled() => Err(ModelsError::new(
                ModelsErrorCode::Auth,
                "This operation was aborted",
            )),
            result = inner => result,
        }
    }
    /// Resolve the selected credential without re-reading the store. A missing
    /// credential permits ambient lookup; an unsupported stored kind does not.
    async fn resolve_with_stored(
        &self,
        provider: &dyn Provider,
        stored: Option<&Credential>,
        overrides: Option<&ProviderEnv>,
        min_oauth_validity_ms: Option<u64>,
        signal: &CancellationToken,
    ) -> Result<Option<AuthResult>, ModelsError> {
        let auth = provider.auth();
        let credential = match stored {
            Some(Credential::ApiKey(key)) => Some(key),
            None => None,
            Some(Credential::OAuth(credential)) => {
                let Some(oauth) = &auth.oauth else {
                    return Ok(None);
                };
                return crate::auth::resolve::resolve_stored_oauth(
                    Arc::clone(&self.registry.credentials),
                    provider.id(),
                    oauth,
                    credential,
                    signal,
                    min_oauth_validity_ms,
                    &self.registry.clock,
                )
                .await
                .map_err(Self::auth_wrap);
            }
        };
        let Some(api_key) = &auth.api_key else {
            return Ok(None);
        };
        let ambient = self.registry.env.as_ref();
        let overlay = overrides.map(|env| OverlayEnv::new(env, ambient));
        (api_key.resolve)(ApiKeyResolveInput {
            credential,
            env: overlay.as_ref().map_or(ambient, |env| env),
            file_exists: self.registry.file_exists.as_ref(),
            signal,
        })
        .await
        .map_err(|e| ModelsError::new(ModelsErrorCode::Auth, e))
    }
    /// `applyAuth` — resolve auth, then merge per-field:
    /// explicit keys for API-key providers only, `auth.baseUrl` onto the model,
    /// `getOpenCodeSessionHeaders → auth.headers → options.headers →
    /// transformHeaders`, `resolution.env ?? options.env`, `identity`
    /// from `withClientIdentity`.
    ///
    /// The caller owns the provider snapshot through dispatch. Looking it
    /// up again by ID could resolve credentials for a replacement provider.
    ///
    /// # Errors
    /// `ModelsError("auth")` when unconfigured.
    pub(super) async fn apply_auth(
        &self,
        provider: &dyn Provider,
        model: &AnyModel,
        options: Option<&RequestOptions>,
    ) -> Result<(AnyModel, RequestParts), ModelsError> {
        let provider_id = provider.id();
        let resolution = self
            .auth_for(
                provider,
                ProviderOrModel::Model(model),
                &overrides_for(options),
            )
            .await?;
        let Some(resolution) = resolution else {
            return Err(ModelsError::new(
                ModelsErrorCode::Auth,
                format!("Provider is not configured: {provider_id}"),
            ));
        };
        let api_key = options
            .filter(|_| provider.auth().api_key.is_some())
            .and_then(|o| o.api_key.clone())
            .or(resolution.auth.api_key);
        let session_headers = options
            .and_then(|o| o.session_id.as_deref())
            .and_then(|id| {
                let target = crate::identity::ClientIdentityTarget {
                    provider: model_ids(model).0.to_owned(),
                    base_url: model_base_url(model),
                };
                crate::identity::get_opencode_session_headers(&target, Some(id))
            })
            .map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(k, v)| (k, serde_json::Value::from(v)))
                    .collect::<serde_json::Map<String, serde_json::Value>>()
            });
        // `resolution.auth.headers` already carries the model headers from
        // `getAuth`, so the wire merge is session below auth below request.
        let headers = merge_headers(
            merge_headers(session_headers.as_ref(), resolution.auth.headers.as_ref()).as_ref(),
            options.and_then(|o| o.headers.as_ref()),
        );
        let headers = match options.and_then(|o| o.transform_headers.as_ref()) {
            Some(transform) => {
                let headers = transform(headers.unwrap_or_default())
                    .await
                    .map_err(|error| {
                        ModelsError::new(ModelsErrorCode::Stream, error.to_string())
                    })?;
                Some(headers)
            }
            None => headers,
        };
        let env = match (resolution.env, options.and_then(|o| o.env.clone())) {
            (Some(a), Some(b)) => Some({
                let mut a = a;
                a.extend(b);
                a
            }),
            (a, b) => a.or(b),
        };
        let identity = merge_client_identity(&[
            self.identity.as_ref(),
            options.and_then(|o| o.identity.as_ref()),
        ]);
        // `requestModel` — `auth.baseUrl` overrides the catalog URL.
        let request_model = match (model.clone(), resolution.auth.base_url) {
            (AnyModel::Chat(mut m), Some(base_url)) => {
                m.base_url = base_url;
                AnyModel::Chat(m)
            }
            (AnyModel::Image(mut m), Some(base_url)) => {
                m.base_url = base_url;
                AnyModel::Image(m)
            }
            (AnyModel::Classifier(mut m), Some(base_url)) => {
                m.base_url = base_url;
                AnyModel::Classifier(m)
            }
            (m, _) => m,
        };
        Ok((
            request_model,
            RequestParts {
                api_key,
                headers,
                env,
                identity,
            },
        ))
    }
    /// `getAuth`'s error wrap: an `AuthError::Models` already carries
    /// the upstream code ("oauth", "auth"); anything else is an
    /// `auth` failure.
    pub(super) fn auth_wrap(error: crate::auth::types::AuthError) -> ModelsError {
        match error {
            crate::auth::types::AuthError::Models(e) => e,
            e => ModelsError::new(ModelsErrorCode::Auth, e.to_string()),
        }
    }
    /// `login(providerId, type, interaction, options)` — run the provider's
    /// interactive login flow and persist the resulting credential under the
    /// credential-store lock. Cancellation or login failure performs zero
    /// writes; once the locked commit has started, this waits for it to finish.
    ///
    /// # Errors
    /// [`ModelsErrorCode::Provider`] when the provider is unknown;
    /// [`ModelsErrorCode::Auth`] on cancellation, unsupported login kind,
    /// flow failure, or storage failure.
    pub async fn login(
        &self,
        provider_id: &str,
        kind: AuthType,
        interaction: Arc<dyn crate::auth::types::AuthInteraction>,
        options: crate::auth::types::LoginOptions,
    ) -> Result<Credential, ModelsError> {
        let signal = interaction.signal();
        if signal.is_cancelled() {
            return Err(ModelsError::new(
                ModelsErrorCode::Auth,
                "This operation was aborted",
            ));
        }
        let Some(provider) = self.get_provider(provider_id) else {
            return Err(ModelsError::new(
                ModelsErrorCode::Provider,
                format!("Unknown provider: {provider_id}"),
            ));
        };
        let auth = provider.auth();
        let login_future = match kind {
            AuthType::OAuth => {
                let Some(login) = auth.oauth.as_ref().and_then(|method| method.login.clone())
                else {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Auth,
                        format!("{} does not support oauth login", provider.name()),
                    ));
                };
                let fut = login(interaction, options);
                let boxed: crate::provider::BoxFuture<'static, Result<Credential, ModelsError>> =
                    Box::pin(async move { fut.await.map(Credential::OAuth) });
                boxed
            }
            AuthType::ApiKey => {
                let Some(login) = auth
                    .api_key
                    .as_ref()
                    .and_then(|method| method.login.clone())
                else {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Auth,
                        format!("{} does not support api_key login", provider.name()),
                    ));
                };
                let fut = login(interaction);
                let boxed: crate::provider::BoxFuture<'static, Result<Credential, ModelsError>> =
                    Box::pin(async move { fut.await.map(Credential::ApiKey) });
                boxed
            }
        };
        let credential = tokio::select! {
            biased;
            () = signal.cancelled() => {
                return Err(ModelsError::new(
                    ModelsErrorCode::Auth,
                    "This operation was aborted",
                ));
            }
            result = login_future => result?,
        };
        self.commit_login_credential(provider_id, credential, &signal)
            .await
    }

    async fn commit_login_credential(
        &self,
        provider_id: &str,
        credential: Credential,
        signal: &CancellationToken,
    ) -> Result<Credential, ModelsError> {
        let store = Arc::clone(&self.registry.credentials);
        let provider = provider_id.to_owned();
        let to_store = credential.clone();
        let commit_signal = signal.clone();
        let commit_state = Arc::new(std::sync::atomic::AtomicU8::new(COMMIT_WAITING));
        let mut task = tokio::spawn(run_commit_modify(
            store,
            provider,
            to_store,
            commit_signal,
            Arc::clone(&commit_state),
        ));
        let result = tokio::select! {
            biased;
            () = signal.cancelled() => {
                if commit_state
                    .compare_exchange(
                        COMMIT_WAITING,
                        COMMIT_CANCELLED,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    )
                    .is_ok()
                {
                    task.abort();
                    return Err(ModelsError::new(
                        ModelsErrorCode::Auth,
                        "This operation was aborted",
                    ));
                }
                task.await
            }
            result = &mut task => result,
        };
        match result {
            Ok(Ok(_)) => Ok(credential),
            Ok(Err(_)) | Err(_)
                if commit_state.load(std::sync::atomic::Ordering::SeqCst) != COMMIT_STARTED
                    && signal.is_cancelled() =>
            {
                Err(ModelsError::new(
                    ModelsErrorCode::Auth,
                    "This operation was aborted",
                ))
            }
            Ok(Err(_)) | Err(_) => Err(ModelsError::credential_write_failed(provider_id)),
        }
    }
    /// `listCredentials` — non-secret metadata for stored credentials.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn list_credentials(
        &self,
    ) -> Result<Vec<crate::auth::types::CredentialInfo>, ModelsError> {
        self.registry
            .credentials
            .list()
            .await
            .map_err(|_| ModelsError::new(ModelsErrorCode::Auth, "Credential store list failed"))
    }
    /// `logout` — remove the provider's credential.
    ///
    /// # Errors
    /// [`ModelsError`] on cancellation or store failures.
    pub async fn logout(
        &self,
        provider_id: &str,
        signal: Option<&CancellationToken>,
    ) -> Result<(), ModelsError> {
        if signal.is_some_and(CancellationToken::is_cancelled) {
            return Err(ModelsError::new(
                ModelsErrorCode::Auth,
                "This operation was aborted",
            ));
        }
        let delete = self.registry.credentials.delete(provider_id);
        let result = match signal {
            Some(signal) => tokio::select! {
                biased;
                () = signal.cancelled() => {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Auth,
                        "This operation was aborted",
                    ));
                }
                result = delete => result,
            },
            None => delete.await,
        };
        result.map_err(|_| ModelsError::credential_write_failed(provider_id))
    }
    /// `checkAuth` — check one credential snapshot without refreshing OAuth.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn check_auth(&self, provider_id: &str) -> Result<Option<AuthCheck>, ModelsError> {
        let Some(provider) = self.get_provider(provider_id) else {
            return Ok(None);
        };
        let credential = self.read_credential(provider.as_ref()).await?;
        let signal = CancellationToken::new();
        self.check_provider_auth(provider.as_ref(), credential.as_ref(), &signal)
            .await
    }
    /// `getAvailable(providerId?)` — models of configured providers. Each
    /// provider's check and model filter use the same credential snapshot.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn get_available(
        &self,
        provider_id: Option<&str>,
    ) -> Result<Vec<Model>, ModelsError> {
        let providers = self.get_authenticated_providers(provider_id).await?;
        Ok(providers
            .into_iter()
            .flat_map(|(p, credential)| p.filter_models(&p.get_models(), credential.as_ref()))
            .collect())
    }
    /// `getAllAvailable(providerId?)` — like [`Self::get_available`] for all model kinds.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn get_all_available(
        &self,
        provider_id: Option<&str>,
    ) -> Result<Vec<AnyModel>, ModelsError> {
        let providers = self.get_authenticated_providers(provider_id).await?;
        Ok(providers
            .into_iter()
            .flat_map(|(p, credential)| {
                p.filter_all_models(&p.get_all_models(), credential.as_ref())
            })
            .collect())
    }
    pub(super) async fn get_authenticated_providers(
        &self,
        provider_id: Option<&str>,
    ) -> Result<Vec<(Arc<dyn Provider>, Option<Credential>)>, ModelsError> {
        let providers: Vec<Arc<dyn Provider>> = provider_id.map_or_else(
            || self.get_providers(),
            |id| self.get_provider(id).into_iter().collect(),
        );
        // Like pi's Promise.all, preserve registry order on success but report a
        // failed read immediately rather than waiting out every queued lock deadline.
        let mut available = vec![None; providers.len()];
        let probes = providers.into_iter().zip(&mut available).map(Ok);
        futures::stream::iter(probes)
            .try_for_each_concurrent(None, |(provider, slot)| async move {
                let credential = self.read_credential(provider.as_ref()).await?;
                let signal = CancellationToken::new();
                let check = self
                    .check_provider_auth(provider.as_ref(), credential.as_ref(), &signal)
                    .await?;
                *slot = check.map(|_| (provider, credential));
                Ok::<_, ModelsError>(())
            })
            .await?;
        Ok(available.into_iter().flatten().collect())
    }
    pub(super) async fn check_provider_auth(
        &self,
        provider: &dyn Provider,
        credential: Option<&Credential>,
        signal: &CancellationToken,
    ) -> Result<Option<AuthCheck>, ModelsError> {
        if let Some(Credential::OAuth(_)) = credential {
            return Ok(provider.auth().oauth.as_ref().map(|_| AuthCheck {
                source: Some(String::from("OAuth")),
                kind: AuthType::OAuth,
            }));
        }
        let auth = provider.auth();
        let Some(api_key) = auth.api_key.as_ref() else {
            return Ok(None);
        };
        let api_credential = match credential {
            Some(Credential::ApiKey(c)) => Some(c),
            _ => None,
        };
        let input = ApiKeyResolveInput {
            credential: api_credential,
            env: self.registry.env.as_ref(),
            file_exists: self.registry.file_exists.as_ref(),
            signal,
        };
        if let Some(check) = api_key.check.as_ref() {
            let source = (check)(input).await.map_err(|e| {
                ModelsError::new(
                    ModelsErrorCode::Auth,
                    format!(
                        "API key auth check failed for provider {}: {e}",
                        provider.id()
                    ),
                )
            })?;
            return Ok(source.map(|source| AuthCheck {
                source: Some(source),
                kind: AuthType::ApiKey,
            }));
        }
        // Resolve only this API-key snapshot. Re-reading the store here
        // could rotate an intervening OAuth login during a status check.
        let resolution = (api_key.resolve)(input)
            .await
            .map_err(|message| ModelsError::new(ModelsErrorCode::Auth, message))?;
        Ok(resolution.map(|r| AuthCheck {
            source: r.source,
            kind: AuthType::ApiKey,
        }))
    }
}

const COMMIT_WAITING: u8 = 0;
const COMMIT_CANCELLED: u8 = 1;
const COMMIT_STARTED: u8 = 2;

async fn run_commit_modify(
    store: Arc<dyn crate::auth::store::CredentialStore>,
    provider: String,
    to_store: Credential,
    commit_signal: CancellationToken,
    commit_state: Arc<std::sync::atomic::AtomicU8>,
) -> Result<Option<Credential>, crate::auth::types::AuthError> {
    store
        .modify(
            &provider,
            Box::new(move |_existing| {
                let state = Arc::clone(&commit_state);
                let sig = commit_signal.clone();
                let val = to_store;
                Box::pin(async move {
                    if sig.is_cancelled()
                        || state
                            .compare_exchange(
                                COMMIT_WAITING,
                                COMMIT_STARTED,
                                std::sync::atomic::Ordering::SeqCst,
                                std::sync::atomic::Ordering::SeqCst,
                            )
                            .is_err()
                    {
                        return Err(crate::auth::types::AuthError::models(
                            ModelsErrorCode::Auth,
                            "This operation was aborted",
                        ));
                    }
                    Ok(Some(val))
                })
            }),
        )
        .await
}
