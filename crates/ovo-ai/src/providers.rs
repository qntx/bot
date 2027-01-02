// Ported from earendil-works/pi packages/ai/src/providers/all.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/amazon-bedrock.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/ant-ling.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/anthropic.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/azure.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/baseten.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/cerebras.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/deepseek.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/fireworks.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/github-copilot.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/google-vertex.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/google.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/groq.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/huggingface.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/kimi-coding.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/meta.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/minimax-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/minimax.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/mistral.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/moonshotai-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/moonshotai.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/nvidia.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/openai-codex.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/openai.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/opencode-go.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/opencode-headers.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/opencode.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/openrouter.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/qwen-token-plan-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/qwen-token-plan-individual-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/qwen-token-plan-individual.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/qwen-token-plan.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/together.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/vercel-ai-gateway.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/xai.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/xiaomi-token-plan-ams.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/xiaomi-token-plan-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/xiaomi-token-plan-sgp.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/xiaomi.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/zai-coding-cn.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/zai.ts (MIT).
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
use crate::api::mistral_conversations::MistralConversationsApi;
use crate::api::openai_codex_responses::OpenAiCodexResponsesApi;
use crate::api::openai_completions::OpenAiCompletionsApi;
use crate::api::openai_responses::OpenAiResponsesApi;
use crate::auth::env::{Env, env_get};
use crate::auth::file_read::FileRead;
use crate::auth::resolve::{ApiKeyAuth, AuthClock, OAuthAuth, system_clock};
use crate::auth::types::{ApiKeyCredential, AuthResult, ModelAuth};
use crate::http::client::HttpClient;
use crate::models::{CreateModelsOptions, Models, create_models};
use crate::models_error::ModelsError;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::{
    ApiDispatch, ChatApi, ModelType, Provider, ProviderAuth, ProviderSpec, SpecProvider,
    create_provider,
};
use crate::stream::AssistantStream;
use crate::transcript::TranscriptContext;
use crate::types::model::Model;

mod cloudflare;
pub use cloudflare::{cloudflare_ai_gateway, cloudflare_workers_ai};
mod radius;
pub use radius::{DEFAULT_RADIUS_GATEWAY, RadiusOptions, normalize_radius_gateway_url, radius};

pub use crate::auth::oauth::GoogleAiUltraClient;

/// Every built-in provider, in upstream's order.
///
/// # Errors
/// Returns a `model_source` error when an embedded catalog does not parse.
pub fn builtin_providers(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    file_read: &Arc<dyn FileRead>,
    clock: &AuthClock,
) -> Result<Vec<Arc<dyn Provider>>, ModelsError> {
    let mut providers: Vec<Arc<dyn Provider>> = Vec::new();
    #[cfg(feature = "bedrock")]
    providers.push(Arc::new(amazon_bedrock(http, env, None)?));
    for spec in [
        ant_ling(http)?,
        anthropic_inner(
            http,
            AnthropicMessagesSettings::default(),
            Some((env, file_read)),
            clock,
        )?,
        azure(http, env)?,
        baseten(http)?,
        cerebras(http)?,
        cloudflare_ai_gateway(http)?,
        cloudflare_workers_ai(http)?,
        deepseek(http)?,
        fireworks(http)?,
        github_copilot_with_clock(http, clock)?,
        google(http)?,
        google_vertex(http, env, file_read)?,
        groq(http)?,
        huggingface(http)?,
        kimi_coding_with_env(http, env, clock)?,
        meta_with_clock(http, clock)?,
        minimax(http)?,
        minimax_cn(http)?,
        mistral(http)?,
        moonshotai(http)?,
        moonshotai_cn(http)?,
        nvidia(http)?,
        openai_with_env(http, clock, Some(Arc::clone(env)))?,
        openai_codex_with_env(http, clock, Some(Arc::clone(env)))?,
        opencode(http)?,
        opencode_go(http)?,
        openrouter_with_env(http, Some(Arc::clone(env)))?,
        qwen_token_plan(http)?,
        qwen_token_plan_cn(http)?,
        qwen_token_plan_individual(http)?,
        qwen_token_plan_individual_cn(http)?,
    ] {
        providers.push(Arc::new(spec));
    }
    #[expect(
        clippy::field_reassign_with_default,
        reason = "RadiusOptions is non_exhaustive"
    )]
    let radius_opts = {
        let mut opts = RadiusOptions::default();
        opts.clock = Some(Arc::clone(clock));
        opts
    };
    providers.push(radius(http, env, radius_opts)?);
    for spec in [
        together(http)?,
        vercel_ai_gateway(http)?,
        xai_with_clock(http, clock)?,
        xiaomi(http)?,
        xiaomi_token_plan_ams(http)?,
        xiaomi_token_plan_cn(http)?,
        xiaomi_token_plan_sgp(http)?,
        zai(http)?,
        zai_coding_cn(http)?,
    ] {
        providers.push(Arc::new(spec));
    }
    Ok(providers)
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
    for provider in builtin_providers(
        http,
        models.auth_env(),
        models.file_read(),
        models.auth_clock(),
    )? {
        models.set_provider(provider);
    }
    Ok(models)
}

/// `amazonBedrockProvider`. The built-in registration uses only the injected
/// environment. Supply a chain here and register the returned provider with
/// [`Models::set_provider`] to allow profile or role lookups.
///
/// # Errors
/// As [`builtin_providers`].
#[cfg(feature = "bedrock")]
pub fn amazon_bedrock(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    chain: Option<Arc<dyn crate::auth::AwsCredentialChain>>,
) -> Result<SpecProvider, ModelsError> {
    use crate::api::bedrock_converse_stream::BedrockConverseStreamApi;
    let mut api = BedrockConverseStreamApi::new(Arc::clone(http), Arc::clone(env));
    if let Some(chain) = chain {
        api = api.with_credential_chain(chain);
    }
    provider(
        "amazon-bedrock",
        "Amazon Bedrock",
        None,
        ApiKeyAuth::custom(
            "AWS credentials or bearer token",
            Arc::new(resolve_bedrock_auth),
        )
        .with_login(Arc::new(login_bedrock)),
        ApiDispatch::Single(Arc::new(api)),
    )
}

// Discovery reports the source, not AWS key material. The adapter resolves
// the final request-scoped credentials only when the call is dispatched.
#[cfg(feature = "bedrock")]
fn bedrock_auth_options() -> Vec<crate::auth::types::AuthSelectOption> {
    use crate::auth::types::AuthSelectOption;
    vec![
        AuthSelectOption {
            id: String::from("bearer-token"),
            label: String::from("Bearer token"),
            description: None,
        },
        AuthSelectOption {
            id: String::from("aws-profile"),
            label: String::from("AWS profile"),
            description: None,
        },
        AuthSelectOption {
            id: String::from("credential-chain"),
            label: String::from("Existing AWS credential chain"),
            description: None,
        },
    ]
}

#[cfg(feature = "bedrock")]
async fn login_bedrock_inner(
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> Result<ApiKeyCredential, ModelsError> {
    use crate::auth::types::{AuthEvent, AuthInfoLink, AuthPrompt, AuthPromptKind};
    use crate::models_error::ModelsErrorCode;
    let signal = interaction.signal();
    let abort = || ModelsError::new(ModelsErrorCode::Auth, "This operation was aborted");
    if signal.is_cancelled() {
        return Err(abort());
    }
    let method = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Select {
                message: String::from("Select Amazon Bedrock authentication method:"),
                options: bedrock_auth_options(),
            },
            signal: None,
        })
        .await?;
    if signal.is_cancelled() {
        return Err(abort());
    }
    if method == "bearer-token" {
        let key = interaction
            .prompt(AuthPrompt {
                kind: AuthPromptKind::Secret {
                    message: String::from("Enter Amazon Bedrock bearer token"),
                    placeholder: None,
                },
                signal: None,
            })
            .await?;
        return Ok(ApiKeyCredential {
            key: Some(secrecy::SecretString::from(key)),
            env: None,
        });
    }
    interaction.notify(AuthEvent::Info {
        message: String::from(
            "Amazon Bedrock supports AWS profiles, IAM credentials, and role-based credentials.",
        ),
        links: vec![AuthInfoLink {
            label: Some(String::from("AWS credential provider chain")),
            url: String::from(
                "https://docs.aws.amazon.com/sdkref/latest/guide/standardized-credentials.html",
            ),
        }],
    });
    if method == "aws-profile" {
        let profile = interaction
            .prompt(AuthPrompt {
                kind: AuthPromptKind::Text {
                    message: String::from("Enter AWS profile name"),
                    placeholder: None,
                },
                signal: None,
            })
            .await?;
        let mut env = Map::new();
        env.insert(String::from("AWS_PROFILE"), Value::from(profile));
        return Ok(ApiKeyCredential {
            key: None,
            env: Some(env),
        });
    }
    if method != "credential-chain" {
        return Err(ModelsError::new(
            ModelsErrorCode::Auth,
            format!("Unknown Amazon Bedrock auth method: {method}"),
        ));
    }
    let _ignored = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Text {
                message: String::from("Configure AWS credentials, then press Enter to continue"),
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    Ok(ApiKeyCredential {
        key: None,
        env: None,
    })
}

#[cfg(feature = "bedrock")]
fn login_bedrock(
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> crate::provider::BoxFuture<'static, Result<ApiKeyCredential, ModelsError>> {
    Box::pin(login_bedrock_inner(interaction))
}

#[cfg(feature = "bedrock")]
fn resolve_bedrock_auth(
    input: crate::auth::resolve::ApiKeyResolveInput<'_>,
) -> crate::provider::BoxFuture<'_, Result<Option<AuthResult>, String>> {
    Box::pin(async move {
        use secrecy::ExposeSecret as _;
        if input.signal.is_cancelled() {
            return Err("Request aborted".into());
        }
        if input
            .credential
            .and_then(|c| c.key.as_ref())
            .is_some_and(|key| !key.expose_secret().is_empty())
        {
            return Ok(crate::auth::resolve::resolve_api_key_env(
                &[],
                input.credential,
                input.env,
            ));
        }
        let stored = input.credential.and_then(|c| c.env.as_ref());
        let profile = stored
            .and_then(|e| e.get("AWS_PROFILE"))
            .and_then(Value::as_str);
        let has = |name| env_get(input.env, name).is_some();
        let (source, env) = if has("AWS_BEARER_TOKEN_BEDROCK") {
            ("AWS_BEARER_TOKEN_BEDROCK", None)
        } else if profile.map_or_else(|| has("AWS_PROFILE"), |v| !v.is_empty()) {
            (
                if profile.is_some() {
                    "stored credential"
                } else {
                    "AWS_PROFILE"
                },
                stored.cloned(),
            )
        } else if has("AWS_ACCESS_KEY_ID") && has("AWS_SECRET_ACCESS_KEY") {
            ("AWS access keys", None)
        } else if has("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
            || has("AWS_CONTAINER_CREDENTIALS_FULL_URI")
        {
            ("ECS task role", None)
        } else if has("AWS_WEB_IDENTITY_TOKEN_FILE") {
            ("web identity token", None)
        } else {
            return Ok(None);
        };
        Ok(Some(AuthResult {
            auth: ModelAuth::default(),
            env,
            source: Some(source.to_owned()),
        }))
    })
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
    anthropic_inner(http, settings, None, &system_clock())
}

type FederationInjection<'a> = (&'a Arc<dyn Env>, &'a Arc<dyn FileRead>);

fn anthropic_inner(
    http: &Arc<HttpClient>,
    settings: AnthropicMessagesSettings,
    injection: Option<FederationInjection<'_>>,
    clock: &AuthClock,
) -> Result<SpecProvider, ModelsError> {
    let api_key = ApiKeyAuth::custom("Anthropic API key", Arc::new(resolve_anthropic_auth))
        .with_login(ApiKeyAuth::secret_key_login("Anthropic API key"));
    let mut api = AnthropicMessagesApi::with_settings(Arc::clone(http), settings);
    let oauth_env = injection.map(|(env, _)| Arc::clone(env));
    if let Some((env, file_read)) = injection {
        api = api.with_federation(Arc::clone(env), Arc::clone(file_read));
    }
    provider_with_oauth(
        "anthropic",
        "Anthropic",
        Some("https://api.anthropic.com"),
        api_key,
        Some(
            crate::auth::oauth::anthropic::anthropic_oauth_with_endpoints(
                http,
                clock,
                crate::auth::oauth::anthropic::AnthropicEndpoints::default(),
                oauth_env,
            ),
        ),
        ApiDispatch::Single(Arc::new(api)),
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
        model: &Model,
        options: &StreamOptions,
    ) -> Result<(Model, StreamOptions), String> {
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

    fn endpoint_error(model: &Model, error: String) -> AssistantStream {
        AssistantStream::failed(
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
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        match self.prepare(model, &options) {
            Ok((resolved, options)) => self.inner.stream(&resolved, context, options),
            Err(error) => Self::endpoint_error(model, error),
        }
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        mut options: SimpleStreamOptions,
    ) -> AssistantStream {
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
    model: &Model,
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
                Some(caller) => caller(&params, &payload_model).await?,
                None => None,
            };
            Ok(match replacement {
                None | Some(Value::Null) => Some(params),
                Some(value) => Some(value),
            })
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
        Some("https://api.deepseek.com"),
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
        Some("https://api.groq.com/openai/v1"),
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
    openai_with_env(http, &system_clock(), None)
}

fn openai_with_env(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    env: Option<Arc<dyn Env>>,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: String::from("openai"),
        name: Some(String::from("OpenAI")),
        base_url: Some(String::from("https://api.openai.com/v1")),
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::env_api_key(
                "OpenAI API key",
                &["OPENAI_API_KEY"],
            )),
            oauth: Some(
                crate::auth::oauth::openai_chatgpt::openai_chatgpt_oauth_with_endpoints(
                    http,
                    clock,
                    crate::auth::oauth::openai_chatgpt::ChatGptEndpoints::default(),
                    env,
                ),
            ),
        },
        models: crate::catalog::models("openai", ModelType::Chat)?,
        api: Some(responses(http)),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: Some(Arc::new(|models, credential| {
            // Sign in with ChatGPT tokens only reach the Responses API; classifiers are rejected.
            if matches!(credential, Some(crate::auth::types::Credential::OAuth(_))) {
                models
                    .iter()
                    .filter(|model| !crate::provider::is_model_type(model, ModelType::Classifier))
                    .cloned()
                    .collect()
            } else {
                models.to_vec()
            }
        })),
    })
}

/// `openaiCodexProvider` — `ChatGPT` OAuth only; explicit request keys do not apply.
///
/// # Errors
/// As [`builtin_providers`].
pub fn openai_codex(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
) -> Result<SpecProvider, ModelsError> {
    openai_codex_with_env(http, clock, None)
}

fn openai_codex_with_env(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
    env: Option<Arc<dyn Env>>,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: String::from("openai-codex"),
        name: Some(String::from("OpenAI Codex")),
        base_url: Some(String::from("https://chatgpt.com/backend-api")),
        headers: None,
        auth: ProviderAuth {
            api_key: None,
            oauth: Some(
                crate::auth::oauth::openai_codex::openai_codex_oauth_with_endpoints(
                    http,
                    clock,
                    crate::auth::oauth::openai_codex::CodexEndpoints::default(),
                    env,
                ),
            ),
        },
        models: crate::catalog::models("openai-codex", ModelType::Chat)?,
        api: Some(ApiDispatch::Single(Arc::new(OpenAiCodexResponsesApi::new(
            Arc::clone(http),
        )))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
}

/// `openrouterProvider` (chat models over both protocols; images and
/// classifiers arrive with their protocols).
///
/// # Errors
/// As [`builtin_providers`].
pub fn openrouter(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    openrouter_with_env(http, None)
}

fn openrouter_with_env(
    http: &Arc<HttpClient>,
    env: Option<Arc<dyn Env>>,
) -> Result<SpecProvider, ModelsError> {
    provider_with_oauth(
        "openrouter",
        "OpenRouter",
        Some("https://openrouter.ai/api/v1"),
        ApiKeyAuth::env_api_key("OpenRouter API key", &["OPENROUTER_API_KEY"]),
        Some(
            crate::auth::oauth::openrouter::openrouter_oauth_with_endpoints(
                http,
                crate::auth::oauth::openrouter::OpenRouterEndpoints::default(),
                env,
            ),
        ),
        by_api([
            ("anthropic-messages", anthropic_messages_api(http)),
            ("openai-completions", completions_api(http)),
        ]),
    )
}

/// `antLingProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn ant_ling(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "ant-ling",
        "Ant Ling",
        Some("https://api.ant-ling.com/v1"),
        ApiKeyAuth::env_api_key("Ant Ling API key", &["ANT_LING_API_KEY"]),
        completions(http),
    )
}

/// `basetenProvider` (chat models; the `TypeSafe` classifier arrives with its
/// protocol).
///
/// # Errors
/// As [`builtin_providers`].
pub fn baseten(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "baseten",
        "Baseten",
        Some("https://inference.baseten.co/v1"),
        ApiKeyAuth::env_api_key("Baseten API key", &["BASETEN_API_KEY"]),
        completions(http),
    )
}

/// `cerebrasProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn cerebras(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "cerebras",
        "Cerebras",
        Some("https://api.cerebras.ai/v1"),
        ApiKeyAuth::env_api_key("Cerebras API key", &["CEREBRAS_API_KEY"]),
        completions(http),
    )
}

/// `fireworksProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn fireworks(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "fireworks",
        "Fireworks",
        Some("https://api.fireworks.ai/inference"),
        ApiKeyAuth::env_api_key("Fireworks API key", &["FIREWORKS_API_KEY"]),
        by_api([
            ("anthropic-messages", anthropic_messages_api(http)),
            ("openai-completions", completions_api(http)),
        ]),
    )
}

fn copilot_account_model_ids(
    credential: Option<&crate::auth::types::Credential>,
    key: &str,
) -> Option<std::collections::HashSet<String>> {
    let Some(crate::auth::types::Credential::OAuth(oauth)) = credential else {
        return None;
    };
    let array = oauth.extra.get(key)?.as_array()?;
    let mut ids = std::collections::HashSet::with_capacity(array.len());
    for entry in array {
        ids.insert(entry.as_str()?.to_owned());
    }
    Some(ids)
}

/// `githubCopilotProvider` (chat models over all three OpenAI/Anthropic
/// protocols; classifiers arrive with their own slices).
///
/// # Errors
/// As [`builtin_providers`].
pub fn github_copilot(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    github_copilot_with_clock(http, &system_clock())
}

fn github_copilot_with_clock(
    http: &Arc<HttpClient>,
    clock: &AuthClock,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: String::from("github-copilot"),
        name: Some(String::from("GitHub Copilot")),
        base_url: Some(String::from("https://api.individual.githubcopilot.com")),
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::env_api_key(
                "GitHub Copilot token",
                &["COPILOT_GITHUB_TOKEN"],
            )),
            oauth: Some(crate::auth::oauth::github_copilot_oauth(http, clock)),
        },
        models: crate::catalog::models("github-copilot", ModelType::Chat)?,
        api: Some(by_api([
            ("anthropic-messages", anthropic_messages_api(http)),
            ("openai-completions", completions_api(http)),
            ("openai-responses", responses_api(http)),
        ])),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: Some(Arc::new(|models, credential| {
            let Some(available) = copilot_account_model_ids(credential, "availableModelIds") else {
                return models.to_vec();
            };
            models
                .iter()
                .filter(|model| available.contains(model.id.as_str()))
                .cloned()
                .collect()
        })),
        filter_all_models: Some(Arc::new(|models, credential| {
            let chat = copilot_account_model_ids(credential, "availableModelIds");
            let classifiers = copilot_account_model_ids(credential, "availableClassifierModelIds");
            models
                .iter()
                .filter(|model| {
                    let available = if crate::provider::is_model_type(model, ModelType::Classifier)
                    {
                        classifiers.as_ref()
                    } else {
                        chat.as_ref()
                    };
                    available.is_none_or(|ids| ids.contains(crate::provider::model_ids(model).1))
                })
                .cloned()
                .collect()
        })),
    })
}

/// `huggingfaceProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn huggingface(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "huggingface",
        "Hugging Face",
        Some("https://router.huggingface.co/v1"),
        ApiKeyAuth::env_api_key("Hugging Face token", &["HF_TOKEN"]),
        completions(http),
    )
}

/// `kimiCodingProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn kimi_coding(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    let env: Arc<dyn Env> = Arc::new(crate::auth::env::MapEnv::default());
    kimi_coding_with_env(http, &env, &system_clock())
}

fn kimi_coding_with_env(
    http: &Arc<HttpClient>,
    env: &Arc<dyn Env>,
    clock: &AuthClock,
) -> Result<SpecProvider, ModelsError> {
    provider_with_oauth(
        "kimi-coding",
        "Kimi For Coding",
        Some("https://api.kimi.com/coding/v1"),
        ApiKeyAuth::env_api_key("Kimi API key", &["KIMI_API_KEY"]),
        Some(crate::auth::oauth::kimi_coding_oauth(http, env, clock)),
        completions(http),
    )
}

/// `metaProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn meta(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    meta_with_clock(http, &system_clock())
}

fn meta_with_clock(http: &Arc<HttpClient>, clock: &AuthClock) -> Result<SpecProvider, ModelsError> {
    provider_with_oauth(
        "meta",
        "Meta",
        Some("https://api.meta.ai/v1"),
        ApiKeyAuth::env_api_key("Meta Model API key", &["META_API_KEY"]),
        Some(crate::auth::oauth::meta_oauth(http, clock)),
        responses(http),
    )
}

/// `minimaxProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn minimax(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "minimax",
        "MiniMax",
        Some("https://api.minimax.io/anthropic"),
        ApiKeyAuth::env_api_key("MiniMax API key", &["MINIMAX_API_KEY"]),
        anthropic_messages(http),
    )
}

/// `minimaxCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn minimax_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "minimax-cn",
        "MiniMax CN",
        Some("https://api.minimaxi.com/anthropic"),
        ApiKeyAuth::env_api_key("MiniMax CN API key", &["MINIMAX_CN_API_KEY"]),
        anthropic_messages(http),
    )
}

/// `mistralProvider` — native Chat Completions with API-key authentication.
/// The standard credential resolver falls back to `MISTRAL_API_KEY`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn mistral(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "mistral",
        "Mistral",
        Some("https://api.mistral.ai"),
        ApiKeyAuth::env_api_key("Mistral API key", &["MISTRAL_API_KEY"]),
        ApiDispatch::Single(Arc::new(MistralConversationsApi::new(Arc::clone(http)))),
    )
}

/// `moonshotaiProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn moonshotai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "moonshotai",
        "Moonshot AI",
        Some("https://api.moonshot.ai/v1"),
        ApiKeyAuth::env_api_key("Moonshot AI API key", &["MOONSHOT_API_KEY"]),
        completions(http),
    )
}

/// `moonshotaiCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn moonshotai_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "moonshotai-cn",
        "Moonshot AI CN",
        Some("https://api.moonshot.cn/v1"),
        ApiKeyAuth::env_api_key("Moonshot AI API key", &["MOONSHOT_API_KEY"]),
        completions(http),
    )
}

/// `nvidiaProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn nvidia(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "nvidia",
        "NVIDIA",
        Some("https://integrate.api.nvidia.com/v1"),
        ApiKeyAuth::env_api_key("NVIDIA API key", &["NVIDIA_API_KEY"]),
        completions(http),
    )
}

/// `opencodeProvider` (chat models; the `TypeSafe` classifier arrives with its
/// protocol). The provider has no base URL: every catalog model carries its
/// protocol-specific endpoint.
///
/// # Errors
/// As [`builtin_providers`].
pub fn opencode(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "opencode",
        "OpenCode Zen",
        None,
        ApiKeyAuth::env_api_key("OpenCode API key", &["OPENCODE_API_KEY"]),
        opencode_apis(http),
    )
}

/// `opencodeGoProvider` (chat models; the `TypeSafe` classifier arrives with its
/// protocol). The provider has no base URL: every catalog model carries its
/// protocol-specific endpoint.
///
/// # Errors
/// As [`builtin_providers`].
pub fn opencode_go(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "opencode-go",
        "OpenCode Go",
        None,
        ApiKeyAuth::env_api_key("OpenCode API key", &["OPENCODE_API_KEY"]),
        opencode_apis(http),
    )
}

/// `qwenTokenPlanProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn qwen_token_plan(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "qwen-token-plan",
        "Qwen Token Plan Team",
        Some("https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"),
        ApiKeyAuth::env_api_key(
            "Qwen Token Plan Team API key",
            &["QWEN_TOKEN_PLAN_TEAM_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"],
        ),
        completions(http),
    )
}

/// `qwenTokenPlanCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn qwen_token_plan_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "qwen-token-plan-cn",
        "Qwen Token Plan Team CN",
        Some("https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"),
        ApiKeyAuth::env_api_key(
            "Qwen Token Plan Team CN API key",
            &[
                "QWEN_TOKEN_PLAN_TEAM_CN_API_KEY",
                "QWEN_TOKEN_PLAN_CN_API_KEY",
            ],
        ),
        completions(http),
    )
}

/// `qwenTokenPlanIndividualProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn qwen_token_plan_individual(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "qwen-token-plan-individual",
        "Qwen Token Plan Individual",
        Some("https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"),
        ApiKeyAuth::env_api_key(
            "Qwen Token Plan Individual API key",
            &[
                "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY",
                "QWEN_TOKEN_PLAN_API_KEY",
            ],
        ),
        completions(http),
    )
}

/// `qwenTokenPlanIndividualCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn qwen_token_plan_individual_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "qwen-token-plan-individual-cn",
        "Qwen Token Plan Individual CN",
        Some("https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"),
        ApiKeyAuth::env_api_key(
            "Qwen Token Plan Individual CN API key",
            &[
                "QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY",
                "QWEN_TOKEN_PLAN_CN_API_KEY",
            ],
        ),
        completions(http),
    )
}

/// `togetherProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn together(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "together",
        "Together",
        Some("https://api.together.ai/v1"),
        ApiKeyAuth::env_api_key("Together API key", &["TOGETHER_API_KEY"]),
        completions(http),
    )
}

/// `vercelAIGatewayProvider` (chat models; the `TypeSafe` classifier arrives
/// with its protocol).
///
/// # Errors
/// As [`builtin_providers`].
pub fn vercel_ai_gateway(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "vercel-ai-gateway",
        "Vercel AI Gateway",
        Some("https://ai-gateway.vercel.sh"),
        ApiKeyAuth::env_api_key("Vercel AI Gateway API key", &["AI_GATEWAY_API_KEY"]),
        anthropic_messages(http),
    )
}

/// `xiaomiProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xiaomi(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "xiaomi",
        "Xiaomi",
        Some("https://api.xiaomimimo.com/v1"),
        ApiKeyAuth::env_api_key("Xiaomi API key", &["XIAOMI_API_KEY"]),
        completions(http),
    )
}

/// `xiaomiTokenPlanAmsProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xiaomi_token_plan_ams(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "xiaomi-token-plan-ams",
        "Xiaomi Token Plan AMS",
        Some("https://token-plan-ams.xiaomimimo.com/v1"),
        ApiKeyAuth::env_api_key(
            "Xiaomi Token Plan AMS API key",
            &["XIAOMI_TOKEN_PLAN_AMS_API_KEY"],
        ),
        completions(http),
    )
}

/// `xiaomiTokenPlanCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xiaomi_token_plan_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "xiaomi-token-plan-cn",
        "Xiaomi Token Plan CN",
        Some("https://token-plan-cn.xiaomimimo.com/v1"),
        ApiKeyAuth::env_api_key(
            "Xiaomi Token Plan CN API key",
            &["XIAOMI_TOKEN_PLAN_CN_API_KEY"],
        ),
        completions(http),
    )
}

/// `xiaomiTokenPlanSgpProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xiaomi_token_plan_sgp(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "xiaomi-token-plan-sgp",
        "Xiaomi Token Plan SGP",
        Some("https://token-plan-sgp.xiaomimimo.com/v1"),
        ApiKeyAuth::env_api_key(
            "Xiaomi Token Plan SGP API key",
            &["XIAOMI_TOKEN_PLAN_SGP_API_KEY"],
        ),
        completions(http),
    )
}

/// `zaiProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn zai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "zai",
        "Z.AI",
        Some("https://api.z.ai/api/coding/paas/v4"),
        ApiKeyAuth::env_api_key("Z.AI API key", &["ZAI_API_KEY"]),
        completions(http),
    )
}

/// `zaiCodingCnProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn zai_coding_cn(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "zai-coding-cn",
        "Z.AI Coding CN",
        Some("https://open.bigmodel.cn/api/coding/paas/v4"),
        ApiKeyAuth::env_api_key("Z.AI Coding CN API key", &["ZAI_CODING_CN_API_KEY"]),
        completions(http),
    )
}

/// `xaiProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn xai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    xai_with_clock(http, &system_clock())
}

fn xai_with_clock(http: &Arc<HttpClient>, clock: &AuthClock) -> Result<SpecProvider, ModelsError> {
    provider_with_oauth(
        "xai",
        "xAI",
        Some("https://api.x.ai/v1"),
        ApiKeyAuth::env_api_key("xAI API key", &["XAI_API_KEY"]),
        Some(crate::auth::oauth::xai_oauth(http, clock)),
        responses(http),
    )
}

/// `googleAiUltraProvider` — opt-in provider using the caller's own Google OAuth client.
/// Not included in [`builtin_providers`].
///
/// # Errors
/// As [`builtin_providers`].
pub fn google_ai_ultra(
    http: &Arc<HttpClient>,
    client: GoogleAiUltraClient,
    clock: &AuthClock,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: String::from("google-ai-ultra"),
        name: Some(String::from("Google AI Ultra plan")),
        base_url: Some(String::from(
            "https://generativelanguage.googleapis.com/v1beta",
        )),
        headers: None,
        auth: ProviderAuth {
            api_key: None,
            oauth: Some(crate::auth::oauth::google_ai_ultra_oauth(
                http, client, clock,
            )),
        },
        models: crate::catalog::models("google-ai-ultra", ModelType::Chat)?,
        api: Some(ApiDispatch::Single(Arc::new(
            crate::api::google_interactions::GoogleInteractionsApi::new(Arc::clone(http)),
        ))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
}

/// `googleProvider`.
///
/// # Errors
/// As [`builtin_providers`].
pub fn google(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "google",
        "Google",
        Some("https://generativelanguage.googleapis.com/v1beta"),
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
            api_key: Some(
                ApiKeyAuth::custom("Google Cloud credentials", Arc::new(resolve_vertex_auth))
                    .with_login(Arc::new(login_vertex)),
            ),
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
fn vertex_auth_options() -> Vec<crate::auth::types::AuthSelectOption> {
    use crate::auth::types::AuthSelectOption;
    vec![
        AuthSelectOption {
            id: String::from("api-key"),
            label: String::from("Google Cloud API key"),
            description: None,
        },
        AuthSelectOption {
            id: String::from("adc"),
            label: String::from("Application Default Credentials"),
            description: None,
        },
        AuthSelectOption {
            id: String::from("service-account"),
            label: String::from("Service account credentials file"),
            description: None,
        },
    ]
}

async fn login_vertex_inner(
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> Result<ApiKeyCredential, ModelsError> {
    use crate::auth::types::{AuthEvent, AuthInfoLink, AuthPrompt, AuthPromptKind};
    use crate::models_error::ModelsErrorCode;
    let signal = interaction.signal();
    let abort = || ModelsError::new(ModelsErrorCode::Auth, "This operation was aborted");
    if signal.is_cancelled() {
        return Err(abort());
    }
    let method = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Select {
                message: String::from("Select Google Vertex AI authentication method:"),
                options: vertex_auth_options(),
            },
            signal: None,
        })
        .await?;
    if signal.is_cancelled() {
        return Err(abort());
    }
    if method == "api-key" {
        let key = interaction
            .prompt(AuthPrompt {
                kind: AuthPromptKind::Secret {
                    message: String::from("Enter Google Cloud API key"),
                    placeholder: None,
                },
                signal: None,
            })
            .await?;
        return Ok(ApiKeyCredential {
            key: Some(secrecy::SecretString::from(key)),
            env: None,
        });
    }
    if method != "adc" && method != "service-account" {
        return Err(ModelsError::new(
            ModelsErrorCode::Auth,
            format!("Unknown Google Vertex AI auth method: {method}"),
        ));
    }
    let message = if method == "adc" {
        "Run `gcloud auth application-default login`, then provide the project and location."
    } else {
        "Provide a service account credentials file, project, and location."
    };
    interaction.notify(AuthEvent::Info {
        message: String::from(message),
        links: vec![AuthInfoLink {
            label: Some(String::from("Application Default Credentials")),
            url: String::from(
                "https://cloud.google.com/docs/authentication/provide-credentials-adc",
            ),
        }],
    });
    let project = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Text {
                message: String::from("Enter Google Cloud project ID"),
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    let location = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Text {
                message: String::from("Enter Google Cloud location"),
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    let mut env = Map::new();
    env.insert(String::from("GOOGLE_CLOUD_PROJECT"), Value::from(project));
    env.insert(String::from("GOOGLE_CLOUD_LOCATION"), Value::from(location));
    if method == "service-account" {
        let credentials_path = interaction
            .prompt(AuthPrompt {
                kind: AuthPromptKind::Text {
                    message: String::from("Enter service account credentials file path"),
                    placeholder: None,
                },
                signal: None,
            })
            .await?;
        env.insert(
            String::from("GOOGLE_APPLICATION_CREDENTIALS"),
            Value::from(credentials_path),
        );
    }
    Ok(ApiKeyCredential {
        key: None,
        env: Some(env),
    })
}

fn login_vertex(
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> crate::provider::BoxFuture<'static, Result<ApiKeyCredential, ModelsError>> {
    Box::pin(login_vertex_inner(interaction))
}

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

fn anthropic_messages_api(http: &Arc<HttpClient>) -> Arc<dyn ChatApi> {
    Arc::new(AnthropicMessagesApi::new(Arc::clone(http)))
}

fn completions_api(http: &Arc<HttpClient>) -> Arc<dyn ChatApi> {
    Arc::new(OpenAiCompletionsApi::new(Arc::clone(http)))
}

fn google_generative_ai_api(http: &Arc<HttpClient>) -> Arc<dyn ChatApi> {
    Arc::new(GoogleGenerativeAiApi::new(Arc::clone(http)))
}

fn responses_api(http: &Arc<HttpClient>) -> Arc<dyn ChatApi> {
    Arc::new(OpenAiResponsesApi::new(Arc::clone(http)))
}

fn anthropic_messages(http: &Arc<HttpClient>) -> ApiDispatch {
    ApiDispatch::Single(anthropic_messages_api(http))
}

fn completions(http: &Arc<HttpClient>) -> ApiDispatch {
    ApiDispatch::Single(completions_api(http))
}

fn responses(http: &Arc<HttpClient>) -> ApiDispatch {
    ApiDispatch::Single(responses_api(http))
}

fn opencode_apis(http: &Arc<HttpClient>) -> ApiDispatch {
    by_api([
        (
            "anthropic-messages",
            opencode_stream(anthropic_messages_api(http)),
        ),
        (
            "google-generative-ai",
            opencode_stream(google_generative_ai_api(http)),
        ),
        ("openai-completions", opencode_stream(completions_api(http))),
        ("openai-responses", opencode_stream(responses_api(http))),
    ])
}

fn by_api<const N: usize>(entries: [(&str, Arc<dyn ChatApi>); N]) -> ApiDispatch {
    ApiDispatch::ByApi(
        entries
            .into_iter()
            .map(|(api, implementation)| (String::from(api), implementation))
            .collect(),
    )
}

/// `withOpenCodeSessionHeader`: a caller-set key of any case wins, even
/// when its value is `null` (which suppresses the header on the wire).
fn with_opencode_session_header(mut options: StreamOptions) -> StreamOptions {
    const HEADER: &str = "x-opencode-session";
    let Some(session_id) = options.session_id.clone() else {
        return options;
    };
    // Upstream's truthiness check: an empty session id is no session.
    if session_id.is_empty() {
        return options;
    }
    let caller_set = options
        .headers
        .as_ref()
        .is_some_and(|headers| headers.keys().any(|key| key.eq_ignore_ascii_case(HEADER)));
    if !caller_set {
        options
            .headers
            .get_or_insert_with(Map::new)
            .insert(String::from(HEADER), Value::from(session_id));
    }
    options
}

/// The private `ProviderStreams` decorator upstream applies to every
/// `OpenCode` API implementation.
struct OpenCodeSessionHeaderApi {
    inner: Arc<dyn ChatApi>,
}

impl ChatApi for OpenCodeSessionHeaderApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.inner
            .stream(model, context, with_opencode_session_header(options))
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let mut options = options;
        options.base = with_opencode_session_header(options.base);
        self.inner.stream_simple(model, context, options)
    }
}

fn opencode_stream(api: Arc<dyn ChatApi>) -> Arc<dyn ChatApi> {
    Arc::new(OpenCodeSessionHeaderApi { inner: api })
}

/// `createProvider` for a built-in provider and its embedded chat models.
fn provider(
    id: &str,
    name: &str,
    base_url: Option<&str>,
    api_key: ApiKeyAuth,
    api: ApiDispatch,
) -> Result<SpecProvider, ModelsError> {
    provider_with_oauth(id, name, base_url, api_key, None, api)
}

fn provider_with_oauth(
    id: &str,
    name: &str,
    base_url: Option<&str>,
    api_key: ApiKeyAuth,
    oauth: Option<OAuthAuth>,
    api: ApiDispatch,
) -> Result<SpecProvider, ModelsError> {
    create_provider(ProviderSpec {
        id: id.to_owned(),
        name: Some(name.to_owned()),
        base_url: base_url.map(str::to_owned),
        headers: None,
        auth: ProviderAuth {
            api_key: Some(api_key),
            oauth,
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
/// keep winning, as in the Anthropic SDK; the adapter performs the
/// identity-token exchange after dispatch.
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
    // Workload identity federation: the adapter exchanges the identity
    // token for a credential. Last in line so keys and
    // `ANTHROPIC_AUTH_TOKEN` keep winning, as in the SDK. The ids are
    // provider config rather than auth, so they travel in `env`.
    let mut federation = Map::new();
    for name in [
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_ORGANIZATION_ID",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
    ] {
        let value = env_get(env, name)?;
        federation.insert(String::from(name), Value::from(value));
    }
    for name in ["ANTHROPIC_SERVICE_ACCOUNT_ID", "ANTHROPIC_WORKSPACE_ID"] {
        if let Some(value) = env_get(env, name) {
            federation.insert(String::from(name), Value::from(value));
        }
    }
    Some(AuthResult {
        auth: ModelAuth::default(),
        env: Some(federation),
        source: Some(String::from("workload identity federation")),
    })
}
