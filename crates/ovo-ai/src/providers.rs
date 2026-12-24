//! The built-in providers ovo registers (upstream `providers/<id>.ts` and
//! `builtinProviders` in `providers/all.ts`): the providers whose chat
//! protocols ovo implements, each with its embedded catalog.
//!
//! Only chat models are registered; image and classifier models arrive with
//! their protocols. OAuth sign-in arrives with the OAuth flows.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::api::anthropic_messages::{AnthropicMessagesApi, AnthropicMessagesSettings};
use crate::api::azure_openai_responses::AzureOpenAiResponsesApi;
use crate::api::google_generative_ai::GoogleGenerativeAiApi;
use crate::api::google_vertex::GoogleVertexApi;
use crate::api::openai_completions::OpenAiCompletionsApi;
use crate::api::openai_responses::OpenAiResponsesApi;
use crate::auth::env::{Env, env_get};
use crate::auth::file_read::FileRead;
use crate::auth::resolve::ApiKeyAuth;
use crate::auth::types::{ApiKeyCredential, AuthResult, ModelAuth};
use crate::http::client::HttpClient;
use crate::models::{CreateModelsOptions, Models, create_models};
use crate::models_error::ModelsError;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::{
    ApiDispatch, ChatApi, ModelType, ProviderAuth, ProviderSpec, SpecProvider, create_provider,
};
use crate::transcript::TranscriptContext;

/// Every built-in provider, in upstream's order.
///
/// # Errors
/// Returns a `model_source` error when an embedded catalog does not parse.
pub fn builtin_providers(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    file_read: &Arc<dyn FileRead>,
) -> Result<Vec<SpecProvider>, ModelsError> {
    Ok(vec![
        anthropic(http)?,
        azure(http, env)?,
        deepseek(http)?,
        google(http)?,
        google_vertex(http, env, file_read)?,
        groq(http)?,
        openai(http)?,
        openrouter(http)?,
        xai(http)?,
    ])
}

/// `builtinModels`: a [`Models`] with every built-in provider registered.
///
/// # Errors
/// As [`builtin_providers`].
pub fn builtin_models(
    options: CreateModelsOptions,
    http: &Arc<HttpClient>,
) -> Result<Arc<Models>, ModelsError> {
    let models = create_models(options);
    for provider in builtin_providers(http, models.auth_env(), models.file_read())? {
        models.set_provider(Arc::new(provider));
    }
    Ok(models)
}

/// `anthropicProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn anthropic(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    anthropic_with_settings(http, AnthropicMessagesSettings::default())
}

/// `anthropicProvider(settings)`: provider-wide Anthropic settings.
///
/// # Errors
/// As [`builtin_providers`].
pub fn anthropic_with_settings(
    http: &Arc<HttpClient>,
    settings: AnthropicMessagesSettings,
) -> Result<SpecProvider, ModelsError> {
    let api_key = ApiKeyAuth::custom("Anthropic API key", Arc::new(resolve_anthropic_auth));
    provider(
        "anthropic",
        "Anthropic",
        "https://api.anthropic.com",
        api_key,
        ApiDispatch::Single(Arc::new(AnthropicMessagesApi::with_settings(
            Arc::clone(http),
            settings,
        ))),
    )
}

/// `azureProvider` — no base url: each request resolves the resource
/// endpoint, and the completions wrapper resolves it before dispatch.
///
/// # Errors
/// As [`builtin_providers`].
pub fn azure(http: &Arc<HttpClient>, env: &Arc<dyn Env>) -> Result<SpecProvider, ModelsError> {
    let responses: Arc<dyn ChatApi> = Arc::new(AzureOpenAiResponsesApi::new(
        Arc::clone(http),
        Arc::clone(env),
    ));
    let completions: Arc<dyn ChatApi> = Arc::new(AzureCompletionsApi::new(
        OpenAiCompletionsApi::new(Arc::clone(http)),
        Arc::clone(env),
    ));
    create_provider(ProviderSpec {
        id: String::from("azure"),
        name: Some(String::from("Azure")),
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::env_api_key(
                "Azure OpenAI API key",
                &["AZURE_OPENAI_API_KEY"],
            )),
            oauth: None,
        },
        models: crate::catalog::models("azure", ModelType::Chat)?,
        api: Some(ApiDispatch::ByApi(
            [
                (String::from("azure-openai-responses"), responses),
                (String::from("openai-completions"), completions),
            ]
            .into(),
        )),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
}

/// The provider wrapper upstream installs around the ordinary Chat
/// Completions adapter: endpoint resolution before dispatch, then the
/// deployment substitution before the caller's `onPayload`.
struct AzureCompletionsApi {
    inner: OpenAiCompletionsApi,
    env: Arc<dyn Env>,
}

impl std::fmt::Debug for AzureCompletionsApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureCompletionsApi")
            .finish_non_exhaustive()
    }
}

impl AzureCompletionsApi {
    const fn new(inner: OpenAiCompletionsApi, env: Arc<dyn Env>) -> Self {
        Self { inner, env }
    }

    fn prepare(
        &self,
        model: &crate::types::model::Model,
        options: &StreamOptions,
    ) -> Result<(crate::types::model::Model, StreamOptions), String> {
        let overrides = crate::api::azure_openai_responses::AzureEndpointOverrides::default();
        let mut resolved = model.clone();
        resolved.base_url = crate::api::azure_openai_responses::resolve_azure_base_url(
            model,
            overrides,
            options.env.as_ref(),
            self.env.as_ref(),
        )?;
        let options = with_azure_deployment_name(model, options, self.env.as_ref());
        Ok((resolved, options))
    }

    fn endpoint_error(
        model: &crate::types::model::Model,
        error: String,
    ) -> crate::stream::AssistantStream {
        crate::stream::AssistantStream::failed(
            crate::types::message::AssistantMessage::empty(
                model,
                crate::stream::accumulator::wall_ms(),
            ),
            error,
        )
    }
}

impl ChatApi for AzureCompletionsApi {
    fn stream(
        &self,
        model: &crate::types::model::Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> crate::stream::AssistantStream {
        match self.prepare(model, &options) {
            Ok((resolved, options)) => self.inner.stream(&resolved, context, options),
            Err(error) => Self::endpoint_error(model, error),
        }
    }

    fn stream_simple(
        &self,
        model: &crate::types::model::Model,
        context: TranscriptContext,
        mut options: SimpleStreamOptions,
    ) -> crate::stream::AssistantStream {
        match self.prepare(model, &options.base) {
            Ok((resolved, base)) => {
                options.base = base;
                self.inner.stream_simple(&resolved, context, options)
            }
            Err(error) => Self::endpoint_error(model, error),
        }
    }
}

/// `withDeploymentName`: the wrapper's hook inserts the deployment as
/// `model`, then invokes the caller's hook. When the caller returns
/// `undefined` or `null`, the deployment-substituted params remain.
fn with_azure_deployment_name(
    model: &crate::types::model::Model,
    options: &StreamOptions,
    ambient_env: &dyn Env,
) -> StreamOptions {
    let deployment = crate::api::azure_openai_responses::resolve_deployment_name(
        model,
        crate::api::azure_openai_responses::AzureEndpointOverrides::default(),
        options.env.as_ref(),
        ambient_env,
    );
    if deployment == model.id {
        return options.clone();
    }
    let caller = options.on_payload.clone();
    let mut wrapped = options.clone();
    wrapped.on_payload = Some(Arc::new(move |payload, payload_model| {
        let mut params = payload.as_object().cloned().unwrap_or_default();
        params.insert("model".into(), Value::from(deployment.clone()));
        let params = Value::Object(params);
        let caller = caller.clone();
        let payload_model = payload_model.clone();
        Box::pin(async move {
            let replacement = match &caller {
                Some(caller) => caller(&params, &payload_model).await,
                None => None,
            };
            match replacement {
                None | Some(Value::Null) => Some(params),
                Some(value) => Some(value),
            }
        })
    }));
    wrapped
}

/// `deepseekProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn deepseek(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "deepseek",
        "DeepSeek",
        "https://api.deepseek.com",
        ApiKeyAuth::env_api_key("DeepSeek API key", &["DEEPSEEK_API_KEY"]),
        completions(http),
    )
}

/// `groqProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn groq(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "groq",
        "Groq",
        "https://api.groq.com/openai/v1",
        ApiKeyAuth::env_api_key("Groq API key", &["GROQ_API_KEY"]),
        completions(http),
    )
}

/// `openaiProvider` (chat models; the Decisions classifier arrives with
/// its protocol).
///
/// # Errors
/// As [`builtin_providers`].
pub fn openai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "openai",
        "OpenAI",
        "https://api.openai.com/v1",
        ApiKeyAuth::env_api_key("OpenAI API key", &["OPENAI_API_KEY"]),
        responses(http),
    )
}

/// `openrouterProvider` (chat models over both protocols; images and
/// classifiers arrive with their protocols).
///
/// # Errors
/// As [`builtin_providers`].
pub fn openrouter(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    let anthropic: Arc<dyn ChatApi> = Arc::new(AnthropicMessagesApi::new(Arc::clone(http)));
    let completions: Arc<dyn ChatApi> = Arc::new(OpenAiCompletionsApi::new(Arc::clone(http)));
    provider(
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        ApiKeyAuth::env_api_key("OpenRouter API key", &["OPENROUTER_API_KEY"]),
        ApiDispatch::ByApi(
            [
                (String::from("anthropic-messages"), anthropic),
                (String::from("openai-completions"), completions),
            ]
            .into(),
        ),
    )
}

/// `xaiProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "xai",
        "xAI",
        "https://api.x.ai/v1",
        ApiKeyAuth::env_api_key("xAI API key", &["XAI_API_KEY"]),
        responses(http),
    )
}

/// `googleProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn google(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "google",
        "Google",
        "https://generativelanguage.googleapis.com/v1beta",
        ApiKeyAuth::env_api_key("Gemini API key", &["GEMINI_API_KEY"]),
        ApiDispatch::Single(Arc::new(GoogleGenerativeAiApi::new(Arc::clone(http)))),
    )
}

/// `googleVertexProvider` — no base url: the adapter derives it from
/// the auth shape (key → global express endpoint; ADC → the
/// location-scoped host).
///
/// # Errors
/// As [`builtin_providers`].
pub fn google_vertex(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    file_read: &Arc<dyn FileRead>,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: String::from("google-vertex"),
        name: Some(String::from("Google Vertex AI")),
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::custom(
                "Google Cloud credentials",
                Arc::new(resolve_vertex_auth),
            )),
            oauth: None,
        },
        models: crate::catalog::models("google-vertex", ModelType::Chat)?,
        api: Some(ApiDispatch::Single(Arc::new(GoogleVertexApi::new(
            Arc::clone(http),
            Arc::clone(env),
            Arc::clone(file_read),
        )))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
}

/// The credential env value exactly as upstream's `??` sees it: an
/// empty string is present, not absent — the ambient env is not
/// consulted then, and the value fails the final truthiness check.
fn vertex_credential_env(credential: Option<&ApiKeyCredential>, name: &str) -> Option<String> {
    credential
        .and_then(|credential| credential.env.as_ref())
        .and_then(|env| env.get(name))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// `vertexAuth.resolve` — an explicit/stored or `GOOGLE_CLOUD_API_KEY`
/// key wins; else Application Default Credentials: the credentials file
/// must exist (explicit path or the gcloud default) and project and
/// location must resolve. The ADC branch carries an empty auth object —
/// the adapter performs the token exchange itself.
fn resolve_vertex_auth(
    input: crate::auth::resolve::ApiKeyResolveInput<'_>,
) -> crate::provider::BoxFuture<'_, Result<Option<AuthResult>, String>> {
    Box::pin(async move {
        use secrecy::ExposeSecret as _;
        let credential = input.credential;
        let stored = credential.and_then(|credential| credential.key.as_ref());
        let (key, from_stored) = stored.map_or_else(
            || {
                (
                    env_get(input.env, "GOOGLE_CLOUD_API_KEY").map(secrecy::SecretString::from),
                    false,
                )
            },
            |key| (Some(key.clone()), true),
        );
        if let Some(key) = key.filter(|key| !key.expose_secret().is_empty()) {
            return Ok(Some(AuthResult {
                auth: ModelAuth {
                    api_key: Some(key),
                    ..ModelAuth::default()
                },
                env: None,
                source: Some(String::from(if from_stored {
                    "stored credential"
                } else {
                    "GOOGLE_CLOUD_API_KEY"
                })),
            }));
        }
        // Probe exactly the path the adapter will later read: request or
        // stored-credential values overlay the injected ambient environment
        // in one effective credential environment.
        let adc_path = credential
            .and_then(|credential| credential.env.as_ref())
            .map_or_else(
                || crate::auth::gcp::acquire::resolve_credentials_path(input.env),
                |provider_env| {
                    let effective_env = crate::auth::env::OverlayEnv::new(provider_env, input.env);
                    crate::auth::gcp::acquire::resolve_credentials_path(&effective_env)
                },
            );
        let has_credentials = adc_path
            .as_deref()
            .is_some_and(|path| input.file_exists.file_exists(path));
        let project = vertex_credential_env(credential, "GOOGLE_CLOUD_PROJECT")
            .or_else(|| env_get(input.env, "GOOGLE_CLOUD_PROJECT"))
            .or_else(|| env_get(input.env, "GCLOUD_PROJECT"));
        let location = vertex_credential_env(credential, "GOOGLE_CLOUD_LOCATION")
            .or_else(|| env_get(input.env, "GOOGLE_CLOUD_LOCATION"));
        // Upstream's truthiness: an empty-string project/location (only
        // reachable through a stored credential env) does not resolve.
        let present = |value: &Option<String>| value.as_deref().is_some_and(|v| !v.is_empty());
        if has_credentials && present(&project) && present(&location) {
            return Ok(Some(AuthResult {
                auth: ModelAuth::default(),
                env: credential.and_then(|credential| credential.env.clone()),
                source: Some(String::from(if credential.is_some() {
                    "stored credential"
                } else {
                    "gcloud application default credentials"
                })),
            }));
        }
        Ok(None)
    })
}

fn completions(http: &Arc<HttpClient>) -> ApiDispatch {
    ApiDispatch::Single(Arc::new(OpenAiCompletionsApi::new(Arc::clone(http))))
}

fn responses(http: &Arc<HttpClient>) -> ApiDispatch {
    ApiDispatch::Single(Arc::new(OpenAiResponsesApi::new(Arc::clone(http))))
}

/// `createProvider` for a built-in provider and its embedded chat models.
fn provider(
    id: &str,
    name: &str,
    base_url: &str,
    api_key: ApiKeyAuth,
    api: ApiDispatch,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: id.to_owned(),
        name: Some(name.to_owned()),
        base_url: Some(base_url.to_owned()),
        headers: None,
        auth: ProviderAuth {
            api_key: Some(api_key),
            oauth: None,
        },
        models: crate::catalog::models(id, ModelType::Chat)?,
        api: Some(api),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
}

/// `anthropicApiKeyAuth().resolve`: a stored key, else
/// `ANTHROPIC_AUTH_TOKEN` as a bearer header, else the OAuth token or API
/// key, else workload identity federation. Federation comes last so keys
/// keep winning, as in the Anthropic SDK; the identity-token exchange is
/// M5, so federation variables alone resolve to `None`.
fn resolve_anthropic_auth(
    input: crate::auth::resolve::ApiKeyResolveInput<'_>,
) -> crate::provider::BoxFuture<'_, Result<Option<AuthResult>, String>> {
    Box::pin(async move { Ok(resolve_anthropic_auth_inner(input.credential, input.env)) })
}

fn resolve_anthropic_auth_inner(
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<AuthResult> {
    if let Some(credential) = credential.filter(|credential| credential.key.is_some()) {
        return crate::auth::resolve::resolve_api_key_env(&[], Some(credential), env);
    }
    if let Some(token) = env_get(env, "ANTHROPIC_AUTH_TOKEN") {
        let mut headers = Map::new();
        headers.insert(
            "Authorization".into(),
            Value::from(format!("Bearer {token}")),
        );
        let auth = ModelAuth {
            headers: Some(headers),
            ..ModelAuth::default()
        };
        return Some(AuthResult {
            auth,
            env: None,
            source: Some(String::from("ANTHROPIC_AUTH_TOKEN")),
        });
    }
    if let Some(found) = crate::auth::resolve::resolve_api_key_env(
        &["ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_API_KEY"],
        None,
        env,
    ) {
        return Some(found);
    }
    // Workload identity federation: upstream exchanges the identity
    // token for a credential, which is M5 — with only federation
    // variables present the provider resolves to no auth.
    None
}
