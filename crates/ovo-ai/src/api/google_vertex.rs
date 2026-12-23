//! The `google-vertex` adapter (upstream `api/google-vertex.ts`).
//!
//! Like [`crate::api::google_generative_ai`] but for Vertex AI: either a
//! Vertex API key (the global express endpoint, no project path) or
//! Application Default Credentials (project/location in the URL, an OAuth
//! bearer token from [`crate::auth::gcp`]).

use serde_json::{Map, Value};

use super::google_shared::{
    GoogleThinking, get_google_budget, resolve_google_thinking_level, to_google_thinking_level,
    uses_google_thinking_level,
};
use crate::auth::env::{Env, env_get};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::transcript::TranscriptContext;
use crate::types::model::Model;

/// The api identifier this adapter serves.
pub const API: &str = "google-vertex";

/// pi passes `apiVersion: "v1"` (`API_VERSION`).
pub const API_VERSION: &str = "v1";

/// The credential marker the login flow stores: it never counts as a key
/// (`GCP_VERTEX_CREDENTIALS_MARKER`).
pub const GCP_VERTEX_CREDENTIALS_MARKER: &str = "gcp-vertex-credentials";

/// `GoogleVertexOptions` — `StreamOptions` plus the vertex-specific fields.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct GoogleVertexOptions {
    /// The underlying `StreamOptions`.
    pub base: StreamOptions,
    /// `toolChoice`.
    pub tool_choice: Option<String>,
    /// `thinking` — `streamSimple` resolves it; `stream` callers set it.
    pub thinking: Option<GoogleThinking>,
    /// `project` — wins over the env vars.
    pub project: Option<String>,
    /// `location` — wins over the env var.
    pub location: Option<String>,
}

impl std::fmt::Debug for GoogleVertexOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleVertexOptions")
            .field("base", &self.base)
            .field("tool_choice", &self.tool_choice)
            .field("project", &self.project)
            .field("location", &self.location)
            .finish_non_exhaustive()
    }
}

impl GoogleVertexOptions {
    /// `streamSimple`'s option resolution, identical in shape to the
    /// Gemini Developer API adapter's.
    ///
    /// # Errors
    /// Upstream's unsupported thinking-level mapping error.
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Result<Self, String> {
        let base = crate::options::build_base_options(model, context, Some(options), None);
        let tool_choice = options.tool_choice.as_ref().map(|choice| {
            match choice {
                crate::types::tool::ToolChoice::Auto => "auto",
                crate::types::tool::ToolChoice::None => "none",
            }
            .to_owned()
        });
        let disabled = || GoogleThinking {
            enabled: false,
            budget_tokens: None,
            level: None,
        };
        let Some(reasoning) = options.reasoning else {
            return Ok(Self {
                base,
                tool_choice,
                thinking: Some(disabled()),
                ..Self::default()
            });
        };
        let clamped = crate::cost::clamp_thinking_level(model, reasoning.into());
        let Some(level) = clamped.thinking() else {
            return Ok(Self {
                base,
                tool_choice,
                thinking: Some(disabled()),
                ..Self::default()
            });
        };
        let resolved = resolve_google_thinking_level(model, level);
        let thinking = match resolved {
            Ok(resolved) if uses_google_thinking_level(model) => GoogleThinking {
                enabled: true,
                budget_tokens: None,
                level: Some(to_google_thinking_level(resolved)),
            },
            Ok(resolved) => GoogleThinking {
                enabled: true,
                budget_tokens: Some(get_google_budget(
                    model,
                    resolved,
                    options.thinking_budgets.as_ref(),
                )),
                level: None,
            },
            Err(error) => return Err(error),
        };
        Ok(Self {
            base,
            tool_choice,
            thinking: Some(thinking),
            ..Self::default()
        })
    }
}

/// `resolveApiKey` — trimmed; empty, the credentials marker and
/// `<placeholder>` shaped keys all mean "no key".
#[must_use]
pub fn resolve_api_key(options: &GoogleVertexOptions) -> Option<String> {
    let key = options
        .base
        .api_key
        .as_ref()
        .map_or_default(secrecy::ExposeSecret::expose_secret)
        .trim();
    if key.is_empty() || key == GCP_VERTEX_CREDENTIALS_MARKER || is_placeholder(key) {
        return None;
    }
    Some(key.to_owned())
}

/// `isPlaceholderApiKey` — `/^<[^>]+>$/`.
fn is_placeholder(key: &str) -> bool {
    key.len() >= 3
        && key.starts_with('<')
        && key.ends_with('>')
        && !key[1..key.len() - 1].contains('>')
}

/// `getProviderEnvValue` — the option env first, then the injected
/// ambient env. Library code never reads the process environment itself.
#[must_use]
pub fn env_value(
    name: &str,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Option<String> {
    if let Some(value) = env
        .and_then(|env| env.get(name))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        return Some(value.to_owned());
    }
    env_get(ambient_env, name)
}

/// `resolveProject` — option, then `GOOGLE_CLOUD_PROJECT`, then
/// `GCLOUD_PROJECT`.
///
/// # Errors
/// Upstream's error when no project resolves.
pub fn resolve_project(
    options: &GoogleVertexOptions,
    ambient_env: &dyn Env,
) -> Result<String, String> {
    let project = options
        .project
        .clone()
        .filter(|project| !project.is_empty())
        .or_else(|| {
            env_value(
                "GOOGLE_CLOUD_PROJECT",
                options.base.env.as_ref(),
                ambient_env,
            )
        })
        .or_else(|| env_value("GCLOUD_PROJECT", options.base.env.as_ref(), ambient_env));
    project.ok_or_else(|| {
        String::from(
            "Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT/GCLOUD_PROJECT or pass project in options.",
        )
    })
}

/// `resolveLocation` — option, then `GOOGLE_CLOUD_LOCATION`.
///
/// # Errors
/// Upstream's error when no location resolves.
pub fn resolve_location(
    options: &GoogleVertexOptions,
    ambient_env: &dyn Env,
) -> Result<String, String> {
    let location = options
        .location
        .clone()
        .filter(|location| !location.is_empty())
        .or_else(|| {
            env_value(
                "GOOGLE_CLOUD_LOCATION",
                options.base.env.as_ref(),
                ambient_env,
            )
        });
    location.ok_or_else(|| {
        String::from(
            "Vertex AI requires a location. Set GOOGLE_CLOUD_LOCATION or pass location in options.",
        )
    })
}

/// `resolveCustomBaseUrl` — a custom base URL exists unless the trimmed
/// value is empty or still carries the `{location}` template.
#[must_use]
pub fn resolve_custom_base_url(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() || trimmed.contains("{location}") {
        return None;
    }
    Some(trimmed.to_owned())
}

/// `baseUrlIncludesApiVersion` — any path segment matching
/// `^v\d+(?:beta\d*)?$`. Slashes split both shapes upstream accepts, so
/// a segment-wise scan covers parseable and unparseable bases alike.
#[must_use]
pub fn base_url_includes_api_version(base_url: &str) -> bool {
    base_url.split('/').any(is_api_version_segment)
}

/// One segment against `^v\d+(?:beta\d*)?$` — `v`, digits, optional
/// `beta` plus digits.
fn is_api_version_segment(segment: &str) -> bool {
    let Some(rest) = segment.strip_prefix('v') else {
        return false;
    };
    let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 {
        return false;
    }
    let tail = &rest[digits..];
    if tail.is_empty() {
        return true;
    }
    let Some(beta_digits) = tail.strip_prefix("beta") else {
        return false;
    };
    // `\d*` — zero digits after `beta` still matches (`v3beta`).
    beta_digits.chars().all(|c| c.is_ascii_digit())
}

/// The host the SDK picks for `location` when no custom base applies.
#[must_use]
pub fn vertex_host(location: &str) -> String {
    if location == "global" {
        String::from("https://aiplatform.googleapis.com")
    } else if location == "us" || location == "eu" {
        format!("https://aiplatform.{location}.rep.googleapis.com")
    } else {
        format!("https://{location}-aiplatform.googleapis.com")
    }
}

/// Build the vertex url base, byte-frozen from the SDK:
///
/// - ADC: `<host>/<version>/projects/<project>/locations/<location>`
/// - API key or custom-COLLECTION: `<base>/<version>`
///
/// where `<version>` is empty when the custom base already carries one
/// (`apiVersion: ""`). `auth_is_key` selects the API-key shape because
/// `createClientWithApiKey` never passes project/location to the SDK. An
/// ADC model path already scoped with `projects/` is not prefixed again.
#[must_use]
pub fn vertex_url_base(
    model: &Model,
    auth_is_key: bool,
    project: Option<&str>,
    location: Option<&str>,
    model_path: &str,
) -> String {
    let custom = resolve_custom_base_url(&model.base_url);
    let (host, version, prepend) = match &custom {
        Some(base) => {
            let version = if base_url_includes_api_version(base) {
                ""
            } else {
                API_VERSION
            };
            // pi always sets `baseUrlResourceScope: COLLECTION` for a
            // custom base, so the project path never prepends.
            (base.trim_end_matches('/').to_owned(), version, false)
        }
        None if auth_is_key => (
            String::from("https://aiplatform.googleapis.com"),
            API_VERSION,
            false,
        ),
        None => {
            let location = location.unwrap_or("global");
            let host = vertex_host(location);
            (
                host,
                API_VERSION,
                project.is_some() && !auth_is_key && !model_path.starts_with("projects/"),
            )
        }
    };
    let mut base = host;
    if !version.is_empty() {
        base.push('/');
        base.push_str(version);
    }
    if prepend && let (Some(project), Some(location)) = (project, location) {
        base.push_str("/projects/");
        base.push_str(project);
        base.push_str("/locations/");
        base.push_str(location);
    }
    base
}

/// One prepared request to `streamGenerateContent`, ready to send.
#[derive(Clone, PartialEq, Eq)]
pub struct VertexRequest {
    /// The full streaming URL.
    pub url: String,
    /// Request headers after pi's merge plus the SDK's additions.
    pub headers: Map<String, Value>,
    /// The exact wire body bytes.
    pub body: Vec<u8>,
}

impl std::fmt::Debug for VertexRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexRequest")
            .field("url", &self.url)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("body", &format_args!("{} bytes", self.body.len()))
            .finish()
    }
}

/// The auth-dependent request metadata: URL base and headers. This is
/// separate from payload construction because the SDK lazily acquires an
/// ADC token only after the payload has been built, hooked and transformed.
#[cfg(feature = "http")]
fn request_metadata(
    model: &Model,
    options: &GoogleVertexOptions,
    adc: Option<&crate::auth::gcp::AdcAuth>,
    model_path: &str,
) -> (String, Map<String, Value>) {
    let api_key = resolve_api_key(options);
    let url_base = vertex_url_base(
        model,
        api_key.is_some(),
        options.project.as_deref(),
        options.location.as_deref(),
        model_path,
    );
    let headers = request_headers(model, &options.base, api_key.as_deref(), adc);
    (url_base, headers)
}

/// The fetch `Headers` value normalization: strip leading and trailing
/// HTTP whitespace (tab, line feed, carriage return and space), leaving
/// the interior untouched.
#[cfg(feature = "http")]
fn trim_http_whitespace(value: &str) -> &str {
    value.trim_matches(|ch| matches!(ch, '\t' | '\n' | '\r' | ' '))
}

/// pi's merged headers plus the SDK's: `content-type` and the auth —
/// `x-goog-api-key` for key auth, `Authorization: Bearer` plus the
/// optional quota project for ADC.
#[cfg(feature = "http")]
fn request_headers(
    model: &Model,
    base: &StreamOptions,
    api_key: Option<&str>,
    adc: Option<&crate::auth::gcp::AdcAuth>,
) -> Map<String, Value> {
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in crate::identity::get_identity_headers(
        &target,
        base.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    ) {
        identity.insert(name, Value::from(value));
    }
    let mut merged = crate::http::headers::provider_headers_to_record(&[
        Some(&identity),
        model.headers.as_ref(),
        base.headers.as_ref(),
    ])
    .unwrap_or_default();
    merged.insert("content-type".into(), Value::from("application/json"));
    if let Some(key) = api_key {
        let key_present = merged
            .keys()
            .any(|name| name.eq_ignore_ascii_case("x-goog-api-key"));
        if !key.is_empty() && !key_present {
            merged.insert("x-goog-api-key".into(), Value::from(key));
        }
    } else if let Some(auth) = adc {
        let auth_present = merged
            .keys()
            .any(|name| name.eq_ignore_ascii_case("authorization"));
        if !auth_present {
            merged.insert(
                "authorization".into(),
                Value::from(format!("Bearer {}", auth.access_token)),
            );
        }
        let quota_present = merged
            .keys()
            .any(|name| name.eq_ignore_ascii_case("x-goog-user-project"));
        if !quota_present && let Some(quota_project) = &auth.quota_project {
            merged.insert(
                "x-goog-user-project".into(),
                Value::from(trim_http_whitespace(quota_project)),
            );
        }
    }
    merged
}

#[cfg(feature = "http")]
mod stream {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;

    use serde_json::Value;

    use super::{
        GoogleVertexOptions, VertexRequest, request_metadata, resolve_api_key, resolve_location,
        resolve_project,
    };
    use crate::api::google_shared::build_params;
    use crate::api::stream_support::{STREAM_CAPACITY, finish, initial_message};
    use crate::auth::env::Env;
    use crate::http::client::HttpClient;
    use crate::options::{SimpleStreamOptions, StreamOptions};
    use crate::provider::ChatApi;
    use crate::stream::AssistantStream;
    use crate::transcript::TranscriptContext;
    use crate::types::model::Model;

    /// The `google-vertex` chat API.
    #[derive(Clone, Debug)]
    pub struct GoogleVertexApi {
        http: Arc<HttpClient>,
        tokens: Arc<crate::auth::gcp::TokenCache>,
        env: Arc<dyn Env>,
        file_read: Arc<dyn crate::auth::file_read::FileRead>,
        tool_counter: Arc<AtomicU64>,
    }

    impl GoogleVertexApi {
        /// An adapter sending requests through the shared `http` pool.
        #[must_use]
        pub fn new(
            http: Arc<HttpClient>,
            env: Arc<dyn Env>,
            file_read: Arc<dyn crate::auth::file_read::FileRead>,
        ) -> Self {
            Self {
                http,
                tokens: Arc::new(crate::auth::gcp::TokenCache::new()),
                env,
                file_read,
                tool_counter: Arc::new(AtomicU64::new(0)),
            }
        }

        /// Prepare one streaming request through the single production
        /// assembly path: resolve scope, build, hook, transform, resolve the
        /// ADC auth material, then compose URL and headers.
        ///
        /// # Errors
        /// Upstream's scope, request-construction, payload-conversion, or
        /// credential-acquisition errors.
        pub async fn prepare(
            &self,
            model: &Model,
            context: &TranscriptContext,
            options: &GoogleVertexOptions,
        ) -> Result<VertexRequest, String> {
            let base = &options.base;
            let signal = base.signal.clone().unwrap_or_default();
            let key = resolve_api_key(options);
            // ADC auth needs project/location up front — upstream's errors
            // surface before any request is built.
            let mut scoped = options.clone();
            if key.is_none() && scoped.project.as_deref().is_none_or(str::is_empty) {
                scoped.project = Some(resolve_project(options, self.env.as_ref())?);
            }
            if key.is_none() && scoped.location.as_deref().is_none_or(str::is_empty) {
                scoped.location = Some(resolve_location(options, self.env.as_ref())?);
            }
            let normalized = crate::transcript::collapse_system_messages(context);
            // The SDK validates and transforms the payload before its lazy auth
            // token acquisition. Keep that order here: request-shape and abort
            // errors win over credential-file and token-exchange errors.
            let params_map = build_params(
                model,
                &normalized,
                &scoped.base,
                scoped.tool_choice.as_deref(),
                scoped.thinking.as_ref(),
            )?;
            // `onPayload` at upstream's call site: the hook's replacement
            // becomes the params whole.
            let mut params = Value::Object(params_map);
            if let Some(hook) = &base.on_payload
                && let Some(next) = hook(&params, model).await
            {
                params = next;
            }
            let transformed = crate::api::google_shared::wire::transform(
                &params,
                crate::api::google_shared::wire::Variant::Vertex,
            )?;
            let adc = if key.is_some() {
                None
            } else {
                Some(
                    crate::auth::gcp::resolve_adc(
                        &self.http,
                        &self.tokens,
                        scoped.base.env.as_ref(),
                        &self.env,
                        &self.file_read,
                        &signal,
                    )
                    .await
                    .map_err(|error| error.to_string())?,
                )
            };
            let (url_base, headers) =
                request_metadata(model, &scoped, adc.as_ref(), &transformed.model_path);
            let url = crate::api::google_shared::stream_generate_content_url(
                &url_base,
                &transformed.model_path,
            );
            Ok(VertexRequest {
                url,
                headers,
                body: transformed.body,
            })
        }

        /// `stream` with the vertex-specific options.
        #[must_use]
        pub fn stream_with(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: GoogleVertexOptions,
        ) -> AssistantStream {
            let base = initial_message(model);
            let model = model.clone();
            let api = self.clone();
            let fallback = base.clone();
            AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                let outcome = run(&api, &model, &context, &options, &mut sender).await;
                finish(sender, outcome, signal.is_cancelled()).await;
            })
            .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
        }
    }

    impl ChatApi for GoogleVertexApi {
        fn stream(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: StreamOptions,
        ) -> AssistantStream {
            let options = GoogleVertexOptions {
                base: options,
                ..GoogleVertexOptions::default()
            };
            self.stream_with(model, context, options)
        }

        /// `streamSimple`: the simple reasoning level clamped to the model.
        fn stream_simple(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: SimpleStreamOptions,
        ) -> AssistantStream {
            let options = match GoogleVertexOptions::from_simple(model, &context, &options) {
                Ok(options) => options,
                Err(error) => return AssistantStream::failed(initial_message(model), error),
            };
            self.stream_with(model, context, options)
        }
    }

    /// Prepare the request through the single assembly path and send it.
    async fn run(
        api: &GoogleVertexApi,
        model: &Model,
        context: &TranscriptContext,
        options: &GoogleVertexOptions,
        sender: &mut crate::stream::AssistantStreamSender,
    ) -> Result<crate::stream::DoneReason, String> {
        let base = &options.base;
        let signal = base.signal.clone().unwrap_or_default();
        let prepared = api.prepare(model, context, options).await?;
        crate::api::google_shared::stream::send_and_fold(
            &api.http,
            crate::api::google_shared::stream::PreparedRequest {
                url: &prepared.url,
                headers: &prepared.headers,
                body: prepared.body,
            },
            crate::api::google_shared::stream::FoldInput {
                model,
                base,
                label: "Google Vertex",
                variant: crate::api::google_shared::wire::Variant::Vertex,
                tool_counter: api.tool_counter.as_ref(),
            },
            &signal,
            sender,
        )
        .await
    }

    #[cfg(test)]
    #[expect(
        clippy::panic,
        clippy::indexing_slicing,
        clippy::excessive_nesting,
        reason = "test code asserts freely"
    )]
    mod adc_stream_tests {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU64;

        use futures::StreamExt;
        use serde_json::json;
        use wiremock::matchers::{method, path, query_param};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        use super::GoogleVertexApi;
        use crate::auth::env::MapEnv;
        use crate::auth::file_read::MapFileRead;
        use crate::auth::gcp::{CachedToken, TokenCache, parse_credentials};
        use crate::http::client::{HttpClient, HttpClientConfig};
        use crate::transcript::normalize_context;
        use crate::types::content::StopReason;
        use crate::types::context::Context;
        use crate::types::model::Model;

        fn user_transcript() -> crate::transcript::TranscriptContext {
            let context: Context = serde_json::from_value(json!({
                "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
            }))
            .unwrap_or_else(|error| panic!("context: {error}"));
            normalize_context(&context)
        }

        fn flash_model() -> Model {
            serde_json::from_value(json!({
                "id": "gemini-2.5-flash",
                "name": "Flash",
                "api": "google-vertex",
                "provider": "google-vertex",
                "baseUrl": "https://{location}-aiplatform.googleapis.com",
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "reasoning": false,
                "contextWindow": 1000,
                "maxTokens": 1000
            }))
            .unwrap_or_else(|error| panic!("model: {error}"))
        }

        fn authorized_user_credential() -> serde_json::Value {
            json!({
                "type": "authorized_user",
                "client_id": "probe-client-id.apps.googleusercontent.com",
                "client_secret": "probe-client-secret",
                "refresh_token": "probe-refresh-token",
            })
        }

        fn adc_api(
            credential_path: &str,
            credential_json: &serde_json::Value,
            mut env_entries: Vec<(String, String)>,
        ) -> GoogleVertexApi {
            let parsed = parse_credentials(credential_json)
                .unwrap_or_else(|error| panic!("credentials: {error}"));
            let cache = TokenCache::new();
            cache.insert(
                &crate::auth::gcp::acquire::cache_key(&parsed),
                CachedToken {
                    access_token: String::from("fixture-access-token"),
                    expires_at_ms: crate::stream::accumulator::wall_ms() + 3_600_000,
                },
            );
            env_entries.push((
                String::from("GOOGLE_CLOUD_PROJECT"),
                String::from("probe-project"),
            ));
            env_entries.push((
                String::from("GOOGLE_CLOUD_LOCATION"),
                String::from("us-central1"),
            ));
            GoogleVertexApi {
                http: Arc::new(HttpClient::new(HttpClientConfig::default())),
                tokens: Arc::new(cache),
                env: Arc::new(MapEnv::new(env_entries)),
                file_read: Arc::new(MapFileRead::new([(
                    String::from(credential_path),
                    credential_json.to_string().into_bytes(),
                )])),
                tool_counter: Arc::new(AtomicU64::new(0)),
            }
        }

        /// parity: AI-API-VERTEX
        ///
        /// Replays the pinned google-auth-library quota-project vectors
        /// through the production ADC preparation path. The token cache is
        /// seeded per credential so no token request leaves the process.
        #[tokio::test]
        async fn vertex_quota_project_vectors() {
            let vectors = ovo_testkit::support::vector("vectors/ai/vertex-request.json");
            let cases: Vec<serde_json::Value> = vectors["cases"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|case| case["kind"].as_str() == Some("quotaProject"))
                .collect();
            assert_eq!(cases.len(), 7, "quotaProject cases");
            for case in &cases {
                let name = case["name"].as_str().unwrap_or("?");
                let credential_path = format!("/virtual/{name}-adc.json");
                let credential_type = case["file"]["type"].as_str().unwrap_or_default();
                let mut credential_json = case["file"].clone();
                if let Some(object) = credential_json.as_object_mut() {
                    match credential_type {
                        "authorized_user" => {
                            object.insert(
                                String::from("client_secret"),
                                json!("probe-client-secret"),
                            );
                            object.insert(
                                String::from("refresh_token"),
                                json!("probe-refresh-token"),
                            );
                        }
                        "service_account" => {
                            object.insert(
                                String::from("private_key"),
                                vectors["serviceAccount"]["private_key"].clone(),
                            );
                        }
                        other => panic!("{name}: unknown credential type {other}"),
                    }
                }
                let mut env_entries = vec![(
                    String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                    credential_path.clone(),
                )];
                if !case["variable"].is_null() {
                    env_entries.push((
                        String::from("GOOGLE_CLOUD_QUOTA_PROJECT"),
                        case["variable"].as_str().unwrap_or_default().to_owned(),
                    ));
                }
                let api = adc_api(&credential_path, &credential_json, env_entries);
                let prepared = api
                    .prepare(
                        &flash_model(),
                        &user_transcript(),
                        &crate::api::google_vertex::GoogleVertexOptions::default(),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{name}: prepare: {error}"));
                let sent: Vec<&str> = prepared
                    .headers
                    .iter()
                    .filter(|(header, _)| header.eq_ignore_ascii_case("x-goog-user-project"))
                    .filter_map(|(_, value)| value.as_str())
                    .collect();
                match case["header"].as_str() {
                    Some(expected) => assert_eq!(sent, vec![expected], "{name}: quota header"),
                    None => assert!(sent.is_empty(), "{name}: unexpected quota header {sent:?}"),
                }
            }
        }

        /// A caller- or model-set quota project is upstream's user-set header:
        /// ADC does not replace it, whatever letter case the setter used.
        #[tokio::test]
        async fn caller_or_model_quota_project_header_wins_case_insensitively() {
            let credential_path = "/virtual/caller-quota-adc.json";
            let mut credential_json = authorized_user_credential();
            if let Some(object) = credential_json.as_object_mut() {
                object.insert(String::from("quota_project_id"), json!("file-user-quota"));
            }
            let api = adc_api(
                credential_path,
                &credential_json,
                vec![(
                    String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                    String::from(credential_path),
                )],
            );
            for (label, model_value, caller_value) in [
                ("caller", None, Some("caller-quota")),
                ("model", Some("model-quota"), None),
            ] {
                let mut model = flash_model();
                if let Some(value) = model_value {
                    let mut headers = serde_json::Map::new();
                    headers.insert(String::from("X-Goog-User-Project"), json!(value));
                    model.headers = Some(headers);
                }
                let mut options = crate::api::google_vertex::GoogleVertexOptions::default();
                if let Some(value) = caller_value {
                    let mut headers = serde_json::Map::new();
                    headers.insert(String::from("X-Goog-User-Project"), json!(value));
                    options.base.headers = Some(headers);
                }
                let prepared = api
                    .prepare(&model, &user_transcript(), &options)
                    .await
                    .unwrap_or_else(|error| panic!("{label}: prepare: {error}"));
                let sent: Vec<(&String, &serde_json::Value)> = prepared
                    .headers
                    .iter()
                    .filter(|(header, _)| header.eq_ignore_ascii_case("x-goog-user-project"))
                    .collect();
                assert_eq!(sent.len(), 1, "{label}: expected exactly one quota header");
                assert_eq!(
                    sent[0].1.as_str(),
                    caller_value.or(model_value),
                    "{label}: quota header"
                );
            }
        }

        /// Upstream's `Headers` normalization strips leading and trailing
        /// HTTP whitespace from the ADC quota project before the request.
        #[tokio::test]
        async fn adc_quota_project_header_strips_surrounding_http_whitespace() {
            for (label, file_value, variable) in [
                ("file", "probe-project\n", None),
                (
                    "env",
                    "file-user-quota",
                    Some(" \t\r\nprobe-project \t\r\n"),
                ),
            ] {
                let credential_path = format!("/virtual/{label}-whitespace-quota-adc.json");
                let mut credential_json = authorized_user_credential();
                if let Some(object) = credential_json.as_object_mut() {
                    object.insert(String::from("quota_project_id"), json!(file_value));
                }
                let mut env_entries = vec![(
                    String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                    credential_path.clone(),
                )];
                if let Some(variable) = variable {
                    env_entries.push((
                        String::from("GOOGLE_CLOUD_QUOTA_PROJECT"),
                        String::from(variable),
                    ));
                }
                let api = adc_api(&credential_path, &credential_json, env_entries);
                let prepared = api
                    .prepare(
                        &flash_model(),
                        &user_transcript(),
                        &crate::api::google_vertex::GoogleVertexOptions::default(),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{label}: prepare: {error}"));
                let sent: Vec<&str> = prepared
                    .headers
                    .iter()
                    .filter(|(header, _)| header.eq_ignore_ascii_case("x-goog-user-project"))
                    .filter_map(|(_, value)| value.as_str())
                    .collect();
                assert_eq!(sent, vec!["probe-project"], "{label}: quota header");
            }
        }

        /// API-key auth never acquires ADC and never emits the ADC quota
        /// header, even when the effective environment carries the variable.
        #[tokio::test]
        async fn api_key_mode_never_sends_quota_project() {
            let credential_path = "/virtual/api-key-quota-adc.json";
            let mut credential_json = authorized_user_credential();
            if let Some(object) = credential_json.as_object_mut() {
                object.insert(String::from("quota_project_id"), json!("file-user-quota"));
            }
            let api = adc_api(
                credential_path,
                &credential_json,
                vec![
                    (
                        String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                        String::from(credential_path),
                    ),
                    (
                        String::from("GOOGLE_CLOUD_QUOTA_PROJECT"),
                        String::from("env-user-quota"),
                    ),
                ],
            );
            let mut options = crate::api::google_vertex::GoogleVertexOptions::default();
            options.base.api_key =
                Some(secrecy::SecretString::from(String::from("vertex-test-key")));
            let prepared = api
                .prepare(&flash_model(), &user_transcript(), &options)
                .await
                .unwrap_or_else(|error| panic!("prepare: {error}"));
            assert!(
                !prepared
                    .headers
                    .keys()
                    .any(|header| header.eq_ignore_ascii_case("x-goog-user-project"))
            );
        }

        /// A malformed `quota_project_id` is absent, never a credential-file
        /// error: empty and non-string values produce no quota header.
        #[tokio::test]
        async fn malformed_quota_project_fields_have_no_header() {
            for (label, value) in [
                ("empty", json!("")),
                ("number", json!(7)),
                ("null", serde_json::Value::Null),
            ] {
                let credential_path = format!("/virtual/{label}-quota-adc.json");
                let mut credential_json = authorized_user_credential();
                if let Some(object) = credential_json.as_object_mut() {
                    object.insert(String::from("quota_project_id"), value);
                }
                let api = adc_api(
                    &credential_path,
                    &credential_json,
                    vec![(
                        String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                        credential_path.clone(),
                    )],
                );
                let prepared = api
                    .prepare(
                        &flash_model(),
                        &user_transcript(),
                        &crate::api::google_vertex::GoogleVertexOptions::default(),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{label}: prepare: {error}"));
                assert!(
                    !prepared
                        .headers
                        .keys()
                        .any(|header| header.eq_ignore_ascii_case("x-goog-user-project")),
                    "{label}: unexpected quota header"
                );
            }
        }

        /// AI-API-VERTEX's successful ADC path: the request carries the cached
        /// bearer token, never an API-key header, at the project-scoped model
        /// endpoint.
        #[tokio::test]
        async fn successful_adc_stream_sends_bearer_without_api_key() {
            let server = MockServer::start().await;
            let sse = concat!(
                r#"data: {"candidates":[{"content":{"parts":[{"text":"ok"}],"role":"model"},"finishReason":"STOP"}]}"#,
                "\r\n\r\n"
            );
            Mock::given(method("POST"))
                .and(path(
                    "/v1/publishers/google/models/gemini-2.5-flash:streamGenerateContent",
                ))
                .and(query_param("alt", "sse"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_string(sse)
                        .insert_header("content-type", "text/event-stream"),
                )
                .mount(&server)
                .await;

            let credential_path = "/virtual/adc.json";
            let client_id = "client-id";
            let refresh_token = "refresh-token";
            let credential_json = json!({
                "type": "authorized_user",
                "client_id": client_id,
                "client_secret": "client-secret",
                "refresh_token": refresh_token,
            });
            let credentials = credential_json.to_string();
            let parsed = parse_credentials(&credential_json)
                .unwrap_or_else(|error| panic!("credentials: {error}"));
            let cache = TokenCache::new();
            cache.insert(
                &crate::auth::gcp::acquire::cache_key(&parsed),
                CachedToken {
                    access_token: String::from("fixture-access-token"),
                    expires_at_ms: crate::stream::accumulator::wall_ms() + 3_600_000,
                },
            );
            let api = GoogleVertexApi {
                http: Arc::new(HttpClient::new(HttpClientConfig::default())),
                tokens: Arc::new(cache),
                env: Arc::new(MapEnv::new([
                    (
                        String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                        String::from(credential_path),
                    ),
                    (
                        String::from("GOOGLE_CLOUD_PROJECT"),
                        String::from("probe-project"),
                    ),
                    (
                        String::from("GOOGLE_CLOUD_LOCATION"),
                        String::from("us-central1"),
                    ),
                ])),
                file_read: Arc::new(MapFileRead::new([(
                    String::from(credential_path),
                    credentials.into_bytes(),
                )])),
                tool_counter: Arc::new(AtomicU64::new(0)),
            };
            let model: Model = serde_json::from_value(json!({
                "id": "gemini-2.5-flash",
                "name": "Flash",
                "api": "google-vertex",
                "provider": "google-vertex",
                "baseUrl": format!("{}/v1", server.uri()),
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "reasoning": false,
                "contextWindow": 1000,
                "maxTokens": 1000
            }))
            .unwrap_or_else(|error| panic!("model: {error}"));
            let context: Context = serde_json::from_value(json!({
                "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
            }))
            .unwrap_or_else(|error| panic!("context: {error}"));
            let mut stream = api.stream_with(
                &model,
                normalize_context(&context),
                crate::api::google_vertex::GoogleVertexOptions::default(),
            );
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Stop, "{message:?}");

            let requests = server.received_requests().await.unwrap_or_default();
            assert_eq!(requests.len(), 1, "expected one model request");
            let request = &requests[0];
            assert_eq!(
                request.url.path(),
                "/v1/publishers/google/models/gemini-2.5-flash:streamGenerateContent"
            );
            assert_eq!(
                request
                    .headers
                    .get("authorization")
                    .and_then(|value| value.to_str().ok()),
                Some("Bearer fixture-access-token")
            );
            assert!(request.headers.get("x-goog-api-key").is_none());
        }

        /// parity: AI-API-VERTEX
        ///
        /// AI-API-VERTEX's production ADC assembly: the catalog base stays
        /// unscoped, project and location resolve only from the effective
        /// environment, and the cached bearer is the exact authorization.
        #[tokio::test]
        async fn adc_request_uses_catalog_base_and_resolved_scope() {
            let credential_path = "/virtual/adc.json";
            let credential_json = json!({
                "type": "authorized_user",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "refresh_token": "refresh-token",
            });
            let parsed = parse_credentials(&credential_json)
                .unwrap_or_else(|error| panic!("credentials: {error}"));
            let cache = TokenCache::new();
            cache.insert(
                &crate::auth::gcp::acquire::cache_key(&parsed),
                CachedToken {
                    access_token: String::from("fixture-access-token"),
                    expires_at_ms: crate::stream::accumulator::wall_ms() + 3_600_000,
                },
            );
            let api = GoogleVertexApi {
                http: Arc::new(HttpClient::new(HttpClientConfig::default())),
                tokens: Arc::new(cache),
                env: Arc::new(MapEnv::new([
                    (
                        String::from("GOOGLE_APPLICATION_CREDENTIALS"),
                        String::from(credential_path),
                    ),
                    (
                        String::from("GOOGLE_CLOUD_PROJECT"),
                        String::from("probe-project"),
                    ),
                    (
                        String::from("GOOGLE_CLOUD_LOCATION"),
                        String::from("us-central1"),
                    ),
                ])),
                file_read: Arc::new(MapFileRead::new([(
                    String::from(credential_path),
                    credential_json.to_string().into_bytes(),
                )])),
                tool_counter: Arc::new(AtomicU64::new(0)),
            };
            let model: Model = serde_json::from_value(json!({
                "id": "gemini-3-pro-preview",
                "name": "Pro",
                "api": "google-vertex",
                "provider": "google-vertex",
                "baseUrl": "https://{location}-aiplatform.googleapis.com",
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "reasoning": false,
                "contextWindow": 1000,
                "maxTokens": 1000
            }))
            .unwrap_or_else(|error| panic!("model: {error}"));
            let context: Context = serde_json::from_value(json!({
                "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
            }))
            .unwrap_or_else(|error| panic!("context: {error}"));
            let prepared = api
                .prepare(
                    &model,
                    &normalize_context(&context),
                    &crate::api::google_vertex::GoogleVertexOptions::default(),
                )
                .await
                .unwrap_or_else(|error| panic!("prepare: {error}"));
            let vectors = ovo_testkit::support::vector("vectors/ai/vertex-request.json");
            let regional = vectors["cases"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|case| case["name"].as_str() == Some("adc-regional"))
                .unwrap_or_else(|| panic!("adc-regional vector"));
            assert_eq!(
                prepared.url,
                regional["request"]["url"].as_str().unwrap_or_default()
            );
            assert_eq!(
                prepared
                    .headers
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
                    .and_then(|(_, value)| value.as_str()),
                Some("Bearer fixture-access-token")
            );
            assert!(
                !prepared
                    .headers
                    .keys()
                    .any(|name| name.eq_ignore_ascii_case("x-goog-api-key"))
            );
        }
    }
}

#[cfg(feature = "http")]
pub use stream::GoogleVertexApi;
