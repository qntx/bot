// Ported from earendil-works/pi packages/ai/src/auth/resolve.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
//! `Models` auth — credential resolution and login/logout.

use std::sync::Arc;

use secrecy::ExposeSecret;
use tokio_util::sync::CancellationToken;

use super::dispatch::model_base_url;
use super::registry::{Models, merge_headers};
use crate::auth::env::Env;
use crate::auth::resolve::AuthResolutionOverrides;
use crate::auth::types::{ApiKeyCredential, AuthResult, Credential};
use crate::http::headers::ProviderHeaders;
use crate::identity::{ClientIdentity, merge_client_identity};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::options::RequestOptions;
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
    }
}

fn oauth_is_fresh(expires: f64, now_ms: f64) -> bool {
    expires.is_finite() && expires > now_ms + 300_000.0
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
    /// [`ModelsError`] for store/resolution failures, including stale OAuth credentials.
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
            .await
            .map_err(Self::auth_wrap)?;
        // `model.headers` merges over the resolved auth headers for
        // any model that carries them (Chat/Image/Classifier).
        let model_headers = match provider_or_model {
            ProviderOrModel::Model(AnyModel::Chat(m)) => m.headers.as_ref(),
            ProviderOrModel::Model(AnyModel::Image(m)) => m.headers.as_ref(),
            ProviderOrModel::Model(AnyModel::Classifier(m)) => m.headers.as_ref(),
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
    /// ambient `auth.apiKey.resolve`. Stored OAuth resolves via
    /// `auth.oauth.to_auth` (refresh is M5 — an expired stored token
    /// surfaces `ModelsErrorCode::Oauth`).
    #[expect(
        clippy::option_if_let_else,
        reason = "the overlay env is assigned to a local inside the branch — `map_or_else` cannot borrow it"
    )]
    pub(super) async fn resolve_provider_auth(
        &self,
        provider: &dyn Provider,
        overrides: &AuthResolutionOverrides,
        signal: &CancellationToken,
    ) -> Result<Option<AuthResult>, crate::auth::types::AuthError> {
        let auth = provider.auth();
        let overlay_env;
        let ambient_env: &dyn Env = match overrides.env.as_ref() {
            Some(overlay) => {
                overlay_env =
                    crate::auth::env::OverlayEnv::new(overlay, self.registry.env.as_ref());
                &overlay_env
            }
            None => self.registry.env.as_ref(),
        };

        if let Some(api_key) = overrides.api_key.as_ref()
            && let Some(api_key_auth) = &auth.api_key
        {
            // Upstream `apiKey.resolve` may throw — `getAuth` wraps it
            // into `ModelsError("auth")`.
            return (api_key_auth.resolve)(crate::auth::resolve::ApiKeyResolveInput {
                credential: Some(&ApiKeyCredential {
                    key: Some(secrecy::SecretString::from(api_key.clone())),
                    env: overrides.env.clone(),
                }),
                env: ambient_env,
                file_exists: self.registry.file_exists.as_ref(),
                signal,
            })
            .await
            .map_err(|e| crate::auth::types::AuthError::models(ModelsErrorCode::Auth, e));
        }

        let stored = self.read_credential(provider).await?;
        match stored {
            Some(Credential::ApiKey(credential)) => {
                let merged = match overrides.env.as_ref() {
                    Some(env) => {
                        let mut e = credential.env.clone().unwrap_or_default();
                        e.extend(env.clone());
                        ApiKeyCredential {
                            key: credential.key,
                            env: Some(e),
                        }
                    }
                    None => credential,
                };
                match &auth.api_key {
                    Some(a) => (a.resolve)(crate::auth::resolve::ApiKeyResolveInput {
                        credential: Some(&merged),
                        env: ambient_env,
                        file_exists: self.registry.file_exists.as_ref(),
                        signal,
                    })
                    .await
                    .map_err(|e| crate::auth::types::AuthError::models(ModelsErrorCode::Auth, e)),
                    None => Ok(None),
                }
            }
            Some(Credential::OAuth(credential)) => {
                let Some(oauth) = &auth.oauth else {
                    return Ok(None);
                };
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(|_| {
                        ModelsError::new(ModelsErrorCode::Oauth, "System clock precedes Unix epoch")
                    })?;
                if credential.access.expose_secret().is_empty()
                    || !oauth_is_fresh(credential.expires, (now.as_secs_f64() * 1000.0).floor())
                {
                    return Err(crate::auth::types::AuthError::models(
                        ModelsErrorCode::Oauth,
                        format!("OAuth refresh failed for {}", provider.id()),
                    ));
                }
                Ok(Some(AuthResult {
                    auth: (oauth.to_auth)(&credential).await,
                    env: None,
                    source: Some("OAuth".into()),
                }))
            }
            None => match &auth.api_key {
                Some(a) => (a.resolve)(crate::auth::resolve::ApiKeyResolveInput {
                    credential: None,
                    env: ambient_env,
                    file_exists: self.registry.file_exists.as_ref(),
                    signal,
                })
                .await
                .map_err(|e| crate::auth::types::AuthError::models(ModelsErrorCode::Auth, e)),
                None => Ok(None),
            },
        }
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
        let fresh = CancellationToken::new();
        let signal = options.and_then(|o| o.signal.as_ref()).unwrap_or(&fresh);
        // `signal.throwIfAborted()` — an aborted signal fails the setup before
        // any provider call, with the signal's default reason (models.ts getAuth).
        if signal.is_cancelled() {
            return Err(ModelsError::new(
                ModelsErrorCode::Auth,
                "This operation was aborted",
            ));
        }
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
        let session_id = options.and_then(|o| o.session_id.clone());
        let session_headers = session_id
            .and_then(|id| {
                let target = crate::identity::ClientIdentityTarget {
                    provider: model_ids(model).0.to_owned(),
                    base_url: model_base_url(model),
                };
                crate::identity::get_opencode_session_headers(&target, Some(id.as_str()))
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
        let env = match (resolution.env.clone(), options.and_then(|o| o.env.clone())) {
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
        let request_model = match (model.clone(), resolution.auth.base_url.clone()) {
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
    /// `login` — store an OAuth credential (M5 flows; upstream
    /// `login` dispatches `provider.auth.oauth.login`). Returns the
    /// upstream error for providers without OAuth auth.
    ///
    /// # Errors
    /// [`ModelsErrorCode::Provider`] when the provider has no OAuth auth
    /// or is unknown; `ModelsError::Oauth` for the stored-credential
    /// path until M5.
    pub async fn login(
        &self,
        provider_id: &str,
        credential: Credential,
    ) -> Result<(), ModelsError> {
        let Some(provider) = self.get_provider(provider_id) else {
            return Err(ModelsError::new(
                ModelsErrorCode::Provider,
                format!("Unknown provider: {provider_id}"),
            ));
        };
        if provider.auth().oauth.is_none() {
            return Err(ModelsError::new(
                ModelsErrorCode::Provider,
                format!("Provider {provider_id} does not support OAuth login"),
            ));
        }
        self.registry
            .credentials
            .modify(
                provider_id,
                Box::new(move |_existing| Box::pin(async move { Some(credential.clone()) })),
            )
            .await
            .map_err(Self::auth_wrap)?;
        Ok(())
    }
    /// `logout` — remove the provider's credential.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn logout(&self, provider_id: &str) -> Result<(), ModelsError> {
        self.registry
            .credentials
            .delete(provider_id)
            .await
            .map_err(Self::auth_wrap)
    }
    /// `checkAuth` — provider configured without refreshing OAuth.
    ///
    /// # Errors
    /// [`ModelsError`] on store failures.
    pub async fn check_auth(&self, provider_id: &str) -> Result<Option<AuthCheck>, ModelsError> {
        let Some(provider) = self.get_provider(provider_id) else {
            return Ok(None);
        };
        let credential = self.read_credential(provider.as_ref()).await?;
        self.check_provider_auth(provider.as_ref(), credential.as_ref())
            .await
    }
    /// `getAvailable(providerId?)` — models of configured providers.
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
    /// `getAllAvailable(providerId?)`.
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
        // Credential read + auth check run concurrently per
        // provider; `join_all` keeps provider order (upstream
        // `getAuthenticatedProviders`).
        let checks = providers.into_iter().map(|provider| async move {
            let credential = self.read_credential(provider.as_ref()).await?;
            let check = self
                .check_provider_auth(provider.as_ref(), credential.as_ref())
                .await?;
            Ok::<_, ModelsError>((provider, check.is_some().then_some(credential)))
        });
        let mut out = Vec::new();
        for result in futures::future::join_all(checks).await {
            let (provider, credential) = result?;
            if let Some(credential) = credential {
                out.push((provider, credential));
            }
        }
        Ok(out)
    }
    pub(super) async fn check_provider_auth(
        &self,
        provider: &dyn Provider,
        credential: Option<&Credential>,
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
        let signal = CancellationToken::new();
        if let Some(check) = api_key.check.as_ref() {
            // models.ts checkProviderAuth: a composed `check` probes —
            // its errors propagate as "API key auth check failed".
            let source = (check)(crate::auth::resolve::ApiKeyResolveInput {
                credential: api_credential,
                env: self.registry.env.as_ref(),
                file_exists: self.registry.file_exists.as_ref(),
                signal: &signal,
            })
            .await
            .map_err(|e| {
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
        // Upstream's fallback resolves; resolution errors propagate.
        let resolution = self
            .resolve_provider_auth(provider, &AuthResolutionOverrides::default(), &signal)
            .await
            .map_err(Self::auth_wrap)?;
        Ok(resolution.map(|r| AuthCheck {
            source: r.source,
            kind: AuthType::ApiKey,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::oauth_is_fresh;

    #[test]
    fn codex_refresh_boundary() {
        let now = 1_800_000_000_000.0;
        assert!(!oauth_is_fresh(now + 299_999.0, now));
        assert!(!oauth_is_fresh(now + 300_000.0, now));
        assert!(oauth_is_fresh(now + 300_001.0, now));
    }
}
