// Ported from earendil-works/pi packages/ai/src/api/cloudflare.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/cloudflare-ai-gateway.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/cloudflare-auth.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/cloudflare-stream.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/cloudflare-workers-ai.ts (MIT).
//! Cloudflare auth resolution and endpoint materialization.

use std::sync::Arc;

use secrecy::ExposeSecret;
use serde_json::{Map, Value};

use super::{anthropic_messages_api, by_api, completions_api, provider, responses_api};
use crate::auth::env::{Env, env_get};
use crate::auth::resolve::ApiKeyAuth;
use crate::auth::types::{ApiKeyCredential, AuthResult, ModelAuth};
use crate::http::client::HttpClient;
use crate::models_error::ModelsError;
use crate::options::{ProviderEnv, SimpleStreamOptions, StreamOptions};
use crate::provider::{ApiDispatch, ChatApi, SpecProvider};
use crate::stream::AssistantStream;
use crate::transcript::TranscriptContext;
use crate::types::message::AssistantMessage;
use crate::types::model::Model;

const CLOUDFLARE_API_KEY: &str = "CLOUDFLARE_API_KEY";
const CLOUDFLARE_ACCOUNT_ID: &str = "CLOUDFLARE_ACCOUNT_ID";
const CLOUDFLARE_GATEWAY_ID: &str = "CLOUDFLARE_GATEWAY_ID";

#[derive(Clone, Copy)]
enum CloudflareKind {
    WorkersAi,
    AiGateway,
}

impl CloudflareKind {
    const fn endpoint_ids(self) -> &'static [&'static str] {
        match self {
            Self::WorkersAi => &[CLOUDFLARE_ACCOUNT_ID],
            Self::AiGateway => &[CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_GATEWAY_ID],
        }
    }
}

/// `cloudflareWorkersAIProvider` (chat Completions; the classifier API is
/// outside this slice and the embedded classifier entries are filtered out).
///
/// `CLOUDFLARE_API_KEY` and `CLOUDFLARE_ACCOUNT_ID` resolve independently
/// from a stored credential before the injected environment; the key is
/// ordinary bearer auth. Endpoint placeholders are materialized per request
/// without mutating the catalog model.
///
/// # Errors
/// As [`super::builtin_providers`].
pub fn cloudflare_workers_ai(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "cloudflare-workers-ai",
        "Cloudflare Workers AI",
        None,
        cloudflare_auth(CloudflareKind::WorkersAi),
        ApiDispatch::Single(cloudflare_streams(
            completions_api(http),
            CloudflareKind::WorkersAi,
        )),
    )
}

/// `cloudflareAIGatewayProvider` — the API map stays pinned to all three
/// chat protocols even when the generated catalog lacks an example of one.
///
/// `CLOUDFLARE_API_KEY`, `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_GATEWAY_ID`
/// resolve independently from a stored credential before the injected
/// environment. Requests send `cf-aig-authorization` while suppressing the
/// protocol's default `Authorization` and `x-api-key` headers unless the
/// caller overrides them; endpoint placeholders are materialized per request
/// without mutating the catalog model.
///
/// # Errors
/// As [`super::builtin_providers`].
pub fn cloudflare_ai_gateway(http: &Arc<HttpClient>) -> Result<SpecProvider, ModelsError> {
    provider(
        "cloudflare-ai-gateway",
        "Cloudflare AI Gateway",
        None,
        cloudflare_auth(CloudflareKind::AiGateway),
        by_api([
            (
                "anthropic-messages",
                cloudflare_streams(anthropic_messages_api(http), CloudflareKind::AiGateway),
            ),
            (
                "openai-completions",
                cloudflare_streams(completions_api(http), CloudflareKind::AiGateway),
            ),
            (
                "openai-responses",
                cloudflare_streams(responses_api(http), CloudflareKind::AiGateway),
            ),
        ]),
    )
}

async fn login_cloudflare(
    kind: CloudflareKind,
    interaction: Arc<dyn crate::auth::types::AuthInteraction>,
) -> Result<ApiKeyCredential, ModelsError> {
    use crate::auth::types::{AuthPrompt, AuthPromptKind};
    let key = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Secret {
                message: String::from("Enter Cloudflare API key"),
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    let account_id = interaction
        .prompt(AuthPrompt {
            kind: AuthPromptKind::Text {
                message: String::from("Enter Cloudflare account ID"),
                placeholder: None,
            },
            signal: None,
        })
        .await?;
    let mut env = Map::new();
    env.insert(String::from(CLOUDFLARE_ACCOUNT_ID), Value::from(account_id));
    if matches!(kind, CloudflareKind::AiGateway) {
        let gateway_id = interaction
            .prompt(AuthPrompt {
                kind: AuthPromptKind::Text {
                    message: String::from("Enter Cloudflare AI Gateway ID"),
                    placeholder: None,
                },
                signal: None,
            })
            .await?;
        env.insert(String::from(CLOUDFLARE_GATEWAY_ID), Value::from(gateway_id));
    }
    Ok(ApiKeyCredential {
        key: Some(secrecy::SecretString::from(key)),
        env: Some(env),
    })
}

fn cloudflare_auth(kind: CloudflareKind) -> ApiKeyAuth {
    ApiKeyAuth::custom(
        "Cloudflare API key",
        Arc::new(move |input| {
            Box::pin(async move { Ok(resolve_cloudflare_auth(kind, input.credential, input.env)) })
        }),
    )
    .with_login(Arc::new(move |interaction| {
        Box::pin(login_cloudflare(kind, interaction))
    }))
}

/// `resolveValue`: each field prefers a present credential value, even an
/// empty one, and only an absent field falls back to the ambient env.
fn cloudflare_value(
    name: &str,
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<String> {
    if let Some(credential) = credential {
        if name == CLOUDFLARE_API_KEY {
            if let Some(key) = credential.key.as_ref() {
                let value = key.expose_secret().to_owned();
                return (!value.is_empty()).then_some(value);
            }
        } else if let Some(value) = credential.env.as_ref().and_then(|values| values.get(name)) {
            return value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(str::to_owned);
        }
    }
    env_get(env, name)
}

struct ResolvedCloudflare {
    api_key: String,
    account_id: String,
    gateway_id: Option<String>,
    source: &'static str,
}

fn resolve_cloudflare_env(
    kind: CloudflareKind,
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<ResolvedCloudflare> {
    let api_key = cloudflare_value(CLOUDFLARE_API_KEY, credential, env)?;
    let account_id = cloudflare_value(CLOUDFLARE_ACCOUNT_ID, credential, env)?;
    let gateway_id = match kind {
        CloudflareKind::WorkersAi => None,
        CloudflareKind::AiGateway => {
            Some(cloudflare_value(CLOUDFLARE_GATEWAY_ID, credential, env)?)
        }
    };
    Some(ResolvedCloudflare {
        api_key,
        account_id,
        gateway_id,
        source: if credential.is_some() {
            "stored credential"
        } else {
            CLOUDFLARE_API_KEY
        },
    })
}

fn resolve_cloudflare_auth(
    kind: CloudflareKind,
    credential: Option<&ApiKeyCredential>,
    env: &dyn Env,
) -> Option<AuthResult> {
    let resolved = resolve_cloudflare_env(kind, credential, env)?;
    let mut resolved_env = Map::new();
    resolved_env.insert(
        String::from(CLOUDFLARE_ACCOUNT_ID),
        Value::from(resolved.account_id),
    );
    if let Some(gateway_id) = resolved.gateway_id {
        resolved_env.insert(String::from(CLOUDFLARE_GATEWAY_ID), Value::from(gateway_id));
    }
    let auth = match kind {
        CloudflareKind::WorkersAi => ModelAuth {
            api_key: Some(secrecy::SecretString::from(resolved.api_key)),
            ..ModelAuth::default()
        },
        CloudflareKind::AiGateway => {
            let mut headers = Map::new();
            headers.insert(
                String::from("cf-aig-authorization"),
                Value::from(format!("Bearer {}", resolved.api_key)),
            );
            headers.insert(String::from("Authorization"), Value::Null);
            headers.insert(String::from("x-api-key"), Value::Null);
            ModelAuth {
                headers: Some(headers),
                ..ModelAuth::default()
            }
        }
    };
    Some(AuthResult {
        auth,
        env: Some(resolved_env),
        source: Some(String::from(resolved.source)),
    })
}

/// `resolveCloudflareModel`: endpoint substitution happens only when an
/// options env exists; unresolved placeholders stay in place, and the catalog
/// model is never mutated.
fn resolve_cloudflare_model(model: &Model, env: Option<&ProviderEnv>) -> Model {
    let Some(env) = env else {
        return model.clone();
    };
    let value = |name: &str, placeholder: &str| {
        env.get(name)
            .and_then(Value::as_str)
            .unwrap_or(placeholder)
            .to_owned()
    };
    let account = value(CLOUDFLARE_ACCOUNT_ID, "{CLOUDFLARE_ACCOUNT_ID}");
    let gateway = value(CLOUDFLARE_GATEWAY_ID, "{CLOUDFLARE_GATEWAY_ID}");
    let base_url = model
        .base_url
        .replace("{CLOUDFLARE_ACCOUNT_ID}", &account)
        .replace("{CLOUDFLARE_GATEWAY_ID}", &gateway);
    let mut resolved = model.clone();
    resolved.base_url = base_url;
    resolved
}

/// `cloudflareStreams` — materialize endpoint placeholders from the effective
/// request env immediately before the wrapped protocol adapter dispatches.
struct CloudflareStreamsApi {
    inner: Arc<dyn ChatApi>,
    kind: CloudflareKind,
}

impl ChatApi for CloudflareStreamsApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        if let Some(name) = invalid_endpoint_id(options.env.as_ref(), self.kind) {
            return invalid_endpoint_stream(model, name);
        }
        let resolved = resolve_cloudflare_model(model, options.env.as_ref());
        self.inner.stream(&resolved, context, options)
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        if let Some(name) = invalid_endpoint_id(options.base.env.as_ref(), self.kind) {
            return invalid_endpoint_stream(model, name);
        }
        let resolved = resolve_cloudflare_model(model, options.base.env.as_ref());
        self.inner.stream_simple(&resolved, context, options)
    }
}

fn cloudflare_streams(inner: Arc<dyn ChatApi>, kind: CloudflareKind) -> Arc<dyn ChatApi> {
    Arc::new(CloudflareStreamsApi { inner, kind })
}

/// A present endpoint ID is part of the URL. Empty and non-string values are
/// rejected at this edge; absent values keep the upstream placeholder behavior.
fn invalid_endpoint_id(env: Option<&ProviderEnv>, kind: CloudflareKind) -> Option<&'static str> {
    let env = env?;
    kind.endpoint_ids().iter().copied().find(|name| {
        env.get(*name)
            .is_some_and(|value| value.as_str().is_none_or(str::is_empty))
    })
}

fn invalid_endpoint_stream(model: &Model, name: &'static str) -> AssistantStream {
    AssistantStream::failed(
        AssistantMessage::empty(model, crate::stream::accumulator::wall_ms()),
        format!("Invalid Cloudflare {name}: expected a non-empty string"),
    )
}
