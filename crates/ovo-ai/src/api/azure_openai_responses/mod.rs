//! The `azure-openai-responses` adapter (upstream
//! `api/azure-openai-responses.ts` and `api/azure-openai-config.ts`).
//!
//! Azure models ship without a base URL: each request resolves the
//! resource endpoint, API version and deployment name from the explicit
//! options, the scoped provider environment and the injected ambient
//! environment. The request body reuses the shared Responses conversion;
//! the streaming side is the private `stream` module.

use std::collections::{BTreeMap, HashMap};

use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};

use crate::api::constrained_sampling::create_grammar_tool_input_properties;
use crate::api::openai_prompt_cache::clamp_openai_prompt_cache_key;
use crate::api::openai_responses::convert::{
    ConvertOptions, ToolOptions, prepare_responses_prompt,
};
use crate::api::openai_responses::{PromptCacheKeyMode, ReasoningSummary, mapped_effort};
use crate::api::openai_sdk::tool_choice_value;
use crate::auth::env::{Env, env_value};
use crate::options::{SimpleStreamOptions, StreamOptions, build_base_options};
use crate::simple_options::resolve_sampling_params;
use crate::text::js_trim;
use crate::transcript::{TranscriptContext, get_declared_tools, resolve_transcript};
use crate::types::model::{Model, ModelThinkingLevel, ThinkingLevel, ThinkingLevelMapValue};

#[cfg(feature = "http")]
mod stream;

#[cfg(feature = "http")]
pub use stream::AzureOpenAiResponsesApi;

/// The api identifier this adapter serves.
pub const API: &str = "azure-openai-responses";

/// Providers whose `call|item` tool call ids keep their item part.
const AZURE_TOOL_CALL_PROVIDERS: [&str; 4] = ["openai", "openai-codex", "opencode", "azure"];

/// The Responses API rejects `max_output_tokens` below 16.
const MIN_OUTPUT_TOKENS: u64 = 16;

/// `DEFAULT_AZURE_API_VERSION`.
const DEFAULT_AZURE_API_VERSION: &str = "v1";

/// `AzureOpenAIResponsesOptions`: the stream options plus Responses and
/// Azure endpoint controls.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct AzureOpenAiResponsesOptions {
    /// The shared stream options.
    pub base: StreamOptions,
    /// The reasoning level; `None` turns reasoning off where the model can.
    pub reasoning_effort: Option<ThinkingLevel>,
    /// `reasoning.summary`; requesting one without an effort implies
    /// `medium`.
    pub reasoning_summary: Option<ReasoningSummary>,
    /// `tool_choice` as sent.
    pub tool_choice: Option<Value>,
    /// `azureBaseUrl` — wins over every resource-name source.
    pub azure_base_url: Option<String>,
    /// `azureResourceName` — builds `https://{resource}.openai.azure.com/openai/v1`.
    pub azure_resource_name: Option<String>,
    /// `azureApiVersion` — the `api-version` query value (`v1` by default).
    pub azure_api_version: Option<String>,
    /// `azureDeploymentName` — sent as the request's `model`.
    pub azure_deployment_name: Option<String>,
}

impl std::fmt::Debug for AzureOpenAiResponsesOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureOpenAiResponsesOptions")
            .field("reasoning_effort", &self.reasoning_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("tool_choice", &self.tool_choice)
            .field(
                "azure_base_url",
                &self
                    .azure_base_url
                    .as_deref()
                    .map(redact_url_for_diagnostics),
            )
            .field("azure_resource_name", &self.azure_resource_name)
            .field("azure_api_version", &self.azure_api_version)
            .field("azure_deployment_name", &self.azure_deployment_name)
            .finish_non_exhaustive()
    }
}

impl AzureOpenAiResponsesOptions {
    /// `streamSimple`'s mapping: the simple reasoning level clamped to the
    /// model, `off` sending no effort.
    #[must_use]
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Self {
        Self {
            base: build_base_options(
                model,
                context,
                Some(options),
                options
                    .base
                    .api_key
                    .as_ref()
                    .map(ExposeSecret::expose_secret),
            ),
            reasoning_effort: options.reasoning.and_then(|level| {
                crate::cost::clamp_thinking_level(model, level.into()).thinking()
            }),
            reasoning_summary: None,
            tool_choice: options.tool_choice.map(tool_choice_value),
            azure_base_url: None,
            azure_resource_name: None,
            azure_api_version: None,
            azure_deployment_name: None,
        }
    }
}

/// One request to the Azure Responses endpoint, ready to send.
#[derive(Clone, PartialEq, Eq)]
pub struct AzureRequest {
    /// `{baseUrl}/responses?api-version=...`, as the SDK's `buildURL`
    /// normalizes it.
    pub url: String,
    /// Request headers after the SDK and `createClient` merge order.
    pub headers: Map<String, Value>,
    /// The JSON body after `onPayload` replacement, byte-identical to the
    /// request upstream sends.
    pub body: Vec<u8>,
    /// The input property of each tool sent as a grammar tool, by name; the
    /// stream maps custom tool-call input onto it.
    pub grammar_tool_input_properties: BTreeMap<String, String>,
}

impl std::fmt::Debug for AzureRequest {
    /// `api-key` and caller authorization headers are credentials; the debug
    /// representation keeps only their names.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureRequest")
            .field("url", &redact_url_for_diagnostics(&self.url))
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("body", &format_args!("{} bytes", self.body.len()))
            .field(
                "grammar_tool_input_properties",
                &self.grammar_tool_input_properties,
            )
            .finish()
    }
}

/// Remove URL components commonly used for credentials before a target is
/// written to Debug output or a stored diagnostic. The transport URL itself
/// is never rewritten here.
fn redact_url_for_diagnostics(raw: &str) -> String {
    if let Ok(mut url) = url::Url::parse(raw) {
        url.set_query(None);
        url.set_fragment(None);
        let _username_result = url.set_username("");
        let _password_result = url.set_password(None);
        return url.to_string().trim_end_matches('/').to_owned();
    }

    let end = raw.find(['?', '#']).unwrap_or(raw.len());
    let without_query = &raw[..end];
    let authority_start = without_query.find("://").map_or(0, |scheme| scheme + 3);
    let rest = &without_query[authority_start..];
    let authority_len = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..authority_len];
    let Some(at) = authority.rfind('@') else {
        return without_query.to_owned();
    };
    format!(
        "{}{}{}",
        &without_query[..authority_start],
        &authority[at + 1..],
        &rest[authority_len..]
    )
}

/// The endpoint and deployment captured as one request snapshot. Keeping
/// the resolution result in-band preserves upstream's stream errors while
/// preventing later environment mutations from retargeting this request.
#[derive(Clone, Debug)]
struct AzureRequestTarget {
    config: Result<AzureConfig, String>,
    deployment_name: String,
}

/// Resolve the environment-dependent target once, in upstream's order:
/// deployment first, then client configuration.
fn resolve_request_target(
    model: &Model,
    overrides: AzureEndpointOverrides<'_>,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> AzureRequestTarget {
    let deployment_name = resolve_deployment_name(model, overrides, env, ambient_env);
    let config = resolve_azure_config(model, overrides, env, ambient_env);
    AzureRequestTarget {
        config,
        deployment_name,
    }
}

/// Endpoint fields shared by the direct adapter and the provider's
/// completions wrapper. Rust's typed provider entry point carries only
/// `StreamOptions`, so the explicit fields are present only on the direct
/// Responses options.
#[derive(Clone, Copy, Default)]
pub(crate) struct AzureEndpointOverrides<'a> {
    pub azure_base_url: Option<&'a str>,
    pub azure_resource_name: Option<&'a str>,
    pub azure_api_version: Option<&'a str>,
    pub azure_deployment_name: Option<&'a str>,
}

impl std::fmt::Debug for AzureEndpointOverrides<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureEndpointOverrides")
            .field(
                "azure_base_url",
                &self.azure_base_url.map(redact_url_for_diagnostics),
            )
            .field("azure_resource_name", &self.azure_resource_name)
            .field("azure_api_version", &self.azure_api_version)
            .field("azure_deployment_name", &self.azure_deployment_name)
            .finish()
    }
}

impl<'a> AzureEndpointOverrides<'a> {
    fn of(options: &'a AzureOpenAiResponsesOptions) -> Self {
        Self {
            azure_base_url: options.azure_base_url.as_deref(),
            azure_resource_name: options.azure_resource_name.as_deref(),
            azure_api_version: options.azure_api_version.as_deref(),
            azure_deployment_name: options.azure_deployment_name.as_deref(),
        }
    }
}

/// The resolved Azure client configuration.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct AzureConfig {
    /// The normalized `baseURL` passed to the SDK.
    pub base_url: String,
    /// The `api-version` default query value.
    pub api_version: String,
}

/// The explicit value first (truthy in JavaScript), then the scoped provider
/// environment and the injected ambient environment.
fn option_or_env(
    explicit: Option<&str>,
    name: &str,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Option<String> {
    explicit
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| env_value(name, env, ambient_env))
}

/// `parseDeploymentNameMap`: comma-separated `model=deployment` entries;
/// JavaScript's `split("=", 2)` drops text after a second `=`, incomplete
/// entries are skipped, both sides are trimmed, and the last entry wins.
fn parse_deployment_name_map(value: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(value) = value else { return map };
    for entry in value.split(',') {
        let trimmed = js_trim(entry);
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split('=');
        let (Some(model_id), Some(deployment_name)) = (parts.next(), parts.next()) else {
            continue;
        };
        if model_id.is_empty() || deployment_name.is_empty() {
            continue;
        }
        map.insert(
            js_trim(model_id).to_owned(),
            js_trim(deployment_name).to_owned(),
        );
    }
    map
}

/// `resolveDeploymentName`: explicit name, then the environment's
/// comma-separated map, then the catalog model id.
pub(crate) fn resolve_deployment_name(
    model: &Model,
    overrides: AzureEndpointOverrides<'_>,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> String {
    if let Some(explicit) = overrides
        .azure_deployment_name
        .filter(|value| !value.is_empty())
    {
        return explicit.to_owned();
    }
    let mapped = parse_deployment_name_map(
        env_value("AZURE_OPENAI_DEPLOYMENT_NAME_MAP", env, ambient_env).as_deref(),
    );
    mapped
        .get(&model.id)
        .filter(|deployment| !deployment.is_empty())
        .cloned()
        .unwrap_or_else(|| model.id.clone())
}

/// `normalizeAzureBaseUrl`: root, `/openai` and `/openai/v1/responses`
/// endpoints on the three Azure host suffixes become `/openai/v1` and lose
/// their query; every other base is preserved as the URL parses.
fn normalize_azure_base_url(base_url: &str) -> Result<String, String> {
    let trimmed = js_trim(base_url).trim_end_matches('/');
    let mut url = url::Url::parse(trimmed).map_err(|_| {
        format!(
            "Invalid Azure OpenAI base URL: {}",
            redact_url_for_diagnostics(base_url)
        )
    })?;
    let host = url.host_str().unwrap_or_default();
    let is_azure_host = host.ends_with(".openai.azure.com")
        || host.ends_with(".cognitiveservices.azure.com")
        || host.ends_with(".ai.azure.com");
    let normalized_path = url.path().trim_end_matches('/');
    if is_azure_host
        && (normalized_path.is_empty()
            || normalized_path == "/"
            || normalized_path == "/openai"
            || normalized_path == "/openai/v1/responses")
    {
        url.set_path("/openai/v1");
        url.set_query(None);
    }
    Ok(url.to_string().trim_end_matches('/').to_owned())
}

impl std::fmt::Debug for AzureConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureConfig")
            .field("base_url", &redact_url_for_diagnostics(&self.base_url))
            .field("api_version", &self.api_version)
            .finish()
    }
}

/// `buildDefaultBaseUrl`.
fn build_default_base_url(resource_name: &str) -> String {
    format!("https://{resource_name}.openai.azure.com/openai/v1")
}

/// `resolveAzureBaseUrl`: base-url sources win over resource-name sources
/// even across the two environments, then `model.baseUrl` is the fallback.
pub(crate) fn resolve_azure_base_url(
    model: &Model,
    overrides: AzureEndpointOverrides<'_>,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Result<String, String> {
    // Both base-url candidates are trimmed before truthiness, so a
    // whitespace-only override falls through exactly like upstream.
    let base_url = overrides
        .azure_base_url
        .map(js_trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            env_value("AZURE_OPENAI_BASE_URL", env, ambient_env).and_then(|value| {
                let trimmed = js_trim(&value);
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            })
        });
    let resource_name = option_or_env(
        overrides.azure_resource_name,
        "AZURE_OPENAI_RESOURCE_NAME",
        env,
        ambient_env,
    );
    let mut resolved = base_url;
    if resolved.is_none()
        && let Some(resource_name) = resource_name
    {
        resolved = Some(build_default_base_url(&resource_name));
    }
    if resolved.is_none() && !model.base_url.is_empty() {
        resolved = Some(model.base_url.clone());
    }
    let Some(resolved) = resolved else {
        return Err(String::from(
            "Azure OpenAI base URL is required. Set AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME, or pass azureBaseUrl, azureResourceName, or model.baseUrl.",
        ));
    };
    normalize_azure_base_url(&resolved)
}

/// `resolveAzureConfig`.
pub(crate) fn resolve_azure_config(
    model: &Model,
    overrides: AzureEndpointOverrides<'_>,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Result<AzureConfig, String> {
    Ok(AzureConfig {
        base_url: resolve_azure_base_url(model, overrides, env, ambient_env)?,
        api_version: option_or_env(
            overrides.azure_api_version,
            "AZURE_OPENAI_API_VERSION",
            env,
            ambient_env,
        )
        .unwrap_or_else(|| DEFAULT_AZURE_API_VERSION.to_owned()),
    })
}

/// The SDK's `buildURL` for `POST /responses` with the Azure client's
/// `api-version` default query. A query on a custom proxy base is merged
/// into the request query; repeated custom keys keep their repeated form.
fn responses_endpoint_url(base_url: &str, api_version: &str) -> Result<String, String> {
    crate::api::openai_sdk::endpoint_url_with_default_query(
        base_url,
        "responses",
        Some(("api-version", api_version)),
    )
}

/// The resolved compat settings Azure reads; unlike the `OpenAI` Responses
/// default, strict mode defaults to true.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors upstream's flat boolean compat surface"
)]
#[derive(Clone, Copy, Debug)]
struct AzureResponsesCompat {
    supports_mid_convo_system_messages: bool,
    supports_strict_mode: bool,
    supports_openai_grammar_tools: bool,
    supports_additional_tools: bool,
    supports_tool_search: bool,
    prompt_cache_key_mode: PromptCacheKeyMode,
}

impl AzureResponsesCompat {
    fn of(model: &Model) -> Self {
        let overrides = model.compat.as_ref();
        let flag = |key: &str, default: bool| {
            overrides
                .and_then(|compat| compat.get(key))
                .and_then(Value::as_bool)
                .unwrap_or(default)
        };
        Self {
            supports_mid_convo_system_messages: flag("supportsMidConvoSystemMessages", false),
            supports_strict_mode: flag("supportsStrictMode", true),
            supports_openai_grammar_tools: flag("supportsOpenAIGrammarTools", false),
            supports_additional_tools: flag("supportsAdditionalTools", false),
            supports_tool_search: flag("supportsToolSearch", false),
            prompt_cache_key_mode: overrides
                .and_then(|compat| compat.get("promptCacheKeyMode"))
                .and_then(Value::as_str)
                .map_or(PromptCacheKeyMode::Auto, |mode| {
                    if mode == "disabled" {
                        PromptCacheKeyMode::Disabled
                    } else {
                        PromptCacheKeyMode::Auto
                    }
                }),
        }
    }

    const fn tool_options(self) -> ToolOptions {
        ToolOptions {
            supports_strict_mode: self.supports_strict_mode,
            supports_openai_grammar_tools: self.supports_openai_grammar_tools,
        }
    }
}

/// `buildParams`: the body in upstream insertion order.
fn build_params(
    model: &Model,
    transcript: &TranscriptContext,
    options: &AzureOpenAiResponsesOptions,
    deployment_name: &str,
    compat: AzureResponsesCompat,
    grammar_tool_input_properties: &BTreeMap<String, String>,
) -> Result<Map<String, Value>, String> {
    let base = &options.base;
    let prepared = prepare_responses_prompt(
        model,
        transcript,
        &AZURE_TOOL_CALL_PROVIDERS,
        &ConvertOptions {
            grammar_tool_input_properties,
            supports_mid_convo_system_messages: compat.supports_mid_convo_system_messages,
            supports_additional_tools: compat.supports_additional_tools,
            supports_tool_search: compat.supports_tool_search,
            tool_options: compat.tool_options(),
            configuration_update_effort: None,
        },
    )?;

    let mut params = Map::new();
    params.insert("model".into(), Value::from(deployment_name));
    params.insert("input".into(), Value::from(prepared.input));
    params.insert("stream".into(), Value::Bool(true));
    if compat.prompt_cache_key_mode != PromptCacheKeyMode::Disabled
        && let Some(key) = clamp_openai_prompt_cache_key(base.session_id.as_deref())
    {
        params.insert("prompt_cache_key".into(), Value::from(key));
    }
    params.insert("store".into(), Value::Bool(false));
    if let Some(max_tokens) = base.max_tokens.filter(|max_tokens| *max_tokens > 0) {
        params.insert(
            "max_output_tokens".into(),
            Value::from(max_tokens.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let Some(temperature) = base.temperature {
        params.insert("temperature".into(), Value::from(temperature));
    }
    if !prepared.request_tools.is_empty() {
        params.insert("tools".into(), Value::from(prepared.request_tools));
    }
    if let Some(tool_choice) = &options.tool_choice {
        params.insert("tool_choice".into(), tool_choice.clone());
    }

    let reasoning_effort = options
        .reasoning_effort
        .map(ThinkingLevel::as_str)
        .or_else(|| options.reasoning_summary.map(|_| "medium"));
    if model.reasoning {
        insert_reasoning(&mut params, model, options, reasoning_effort);
    }
    // Last, so model and request sampling parameters override named fields.
    let level = match (options.reasoning_effort, options.reasoning_summary) {
        (Some(level), _) => ModelThinkingLevel::from(level),
        (None, Some(_)) => ModelThinkingLevel::Medium,
        (None, None) => ModelThinkingLevel::Off,
    };
    if let Some(sampling) = resolve_sampling_params(model, level, base.sampling_params.as_ref()) {
        params.extend(sampling);
    }
    Ok(params)
}

/// The `reasoning` and `include` fields of a reasoning model.
fn insert_reasoning(
    params: &mut Map<String, Value>,
    model: &Model,
    options: &AzureOpenAiResponsesOptions,
    effort: Option<&str>,
) {
    const ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";
    if let Some(effort) = effort {
        let requested = if options.reasoning_effort.is_some() {
            mapped_effort(model, effort)
        } else {
            effort
        };
        let summary = options
            .reasoning_summary
            .map_or("auto", ReasoningSummary::as_str);
        params.insert(
            "reasoning".into(),
            json!({ "effort": requested, "summary": summary }),
        );
        params.insert("include".into(), json!([ENCRYPTED_REASONING]));
    } else {
        let off = model
            .thinking_level_map
            .as_ref()
            .and_then(|map| map.value_for("off"));
        match off {
            Some(ThinkingLevelMapValue::Unsupported) => {}
            Some(ThinkingLevelMapValue::Value(value)) => {
                params.insert("reasoning".into(), json!({ "effort": value }));
            }
            None => {
                params.insert("reasoning".into(), json!({ "effort": "none" }));
            }
        }
    }
}

/// `createClient`'s request headers: the SDK accept header and `api-key`,
/// then identity, model and request overlays with null suppression, and
/// finally the JSON body content type. No bearer or affinity header is
/// automatic on Azure.
fn azure_request_headers(
    model: &Model,
    options: &StreamOptions,
    api_key: &str,
) -> Map<String, Value> {
    let mut sdk = Map::new();
    sdk.insert("Accept".into(), Value::from("application/json"));
    sdk.insert("api-key".into(), Value::from(api_key));
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let identity: Map<String, Value> = crate::identity::get_identity_headers(
        &target,
        options.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    )
    .into_iter()
    .map(|(name, value)| (name, Value::from(value)))
    .collect();
    let mut body = Map::new();
    body.insert("Content-Type".into(), Value::from("application/json"));
    crate::http::headers::provider_headers_to_record(&[
        Some(&sdk),
        Some(&identity),
        model.headers.as_ref(),
        options.headers.as_ref(),
        Some(&body),
    ])
    .unwrap_or_default()
}

/// Build a request from the target captured when the stream or prepare future was created.
async fn build_request_with_target(
    model: &Model,
    context: &TranscriptContext,
    options: &AzureOpenAiResponsesOptions,
    target: &AzureRequestTarget,
) -> Result<AzureRequest, String> {
    let base = &options.base;
    let api_key = base
        .api_key
        .as_ref()
        .map(ExposeSecret::expose_secret)
        .filter(|key| !key.is_empty())
        .ok_or_else(|| format!("No API key for provider: {}", model.provider))?;
    let config = target.config.clone()?;
    let deployment_name = target.deployment_name.clone();
    let compat = AzureResponsesCompat::of(model);
    let transcript = resolve_transcript(context, Some(compat.supports_mid_convo_system_messages));
    let grammar_tool_input_properties = create_grammar_tool_input_properties(
        &get_declared_tools(transcript.messages()),
        compat.supports_openai_grammar_tools,
    )
    .map_err(|error| error.to_string())?;
    let params = build_params(
        model,
        &transcript,
        options,
        &deployment_name,
        compat,
        &grammar_tool_input_properties,
    )?;
    let params_value = Value::Object(params);
    let initial_body = crate::json::to_vec(&params_value).map_err(|error| error.to_string())?;
    let body = crate::api::stream_support::on_payload_body(
        base,
        &params_value,
        &initial_body,
        model,
        crate::api::stream_support::PayloadMerge::Replace,
        None,
    )
    .await?;
    Ok(AzureRequest {
        url: responses_endpoint_url(&config.base_url, &config.api_version)?,
        headers: azure_request_headers(model, base, api_key),
        body,
        grammar_tool_input_properties,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployment_map_matches_javascript_split_limit() {
        let map = parse_deployment_name_map(Some(" a = one ,b=two=c,a=last,bad,=no"));
        assert_eq!(map.get("a"), Some(&String::from("last")));
        assert_eq!(map.get("b"), Some(&String::from("two")));
        assert!(!map.contains_key("bad"));
    }

    #[test]
    #[expect(clippy::panic, reason = "test code asserts freely")]
    fn query_encoding_uses_qs_rfc3986() {
        assert_eq!(
            crate::api::openai_sdk::endpoint_url_with_default_query(
                "https://proxy.example.com/v1?x=a%20b%2Bc",
                "responses",
                Some(("api-version", "2025-04-01 preview+*/~")),
            )
            .unwrap_or_else(|error| panic!("url: {error}")),
            "https://proxy.example.com/v1/responses?x=a%20b%2Bc&api-version=2025-04-01%20preview%2B%2A%2F~"
        );
    }
}
