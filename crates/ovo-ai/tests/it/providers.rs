// Ported from earendil-works/pi packages/ai/test/azure-models.test.ts (MIT).
//! `AI-PROVIDERS-ALL`: the built-in providers against pi's
//! `builtinProviders()`.

use std::future::Future;
use std::pin::Pin;
use std::{path::Path, sync::Arc};

use futures::StreamExt;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::auth::file_exists::MapFileExists;
use ovo_ai::auth::file_read::{FileRead, MapFileRead, NoFileRead};
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{ApiKeyCredential, AuthResult, Credential};
use ovo_ai::auth::types::{AuthError, CredentialInfo, OAuthCredential};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::{CreateModelsOptions, Models};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::{ModelType, Provider, SpecProvider, model_ids};
use ovo_ai::providers::{builtin_models, builtin_providers};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::api::Api;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

const ADC_VECTOR_HOME: &str = "/home/vertex-adc";
const ADC_VECTOR_DEFAULT: &str =
    "/home/vertex-adc/.config/gcloud/application_default_credentials.json";
const ADC_FILE_NAME: &str = "application_default_credentials.json";

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/providers.json")
        .into_iter()
        .filter(|case| cfg!(feature = "bedrock") || case["id"] != "amazon-bedrock")
        .collect()
}

/// The platform-native form of the frozen default-home ADC fixture. The
/// frozen vector stays Unix-shaped; Windows replay maps that home root to
/// `APPDATA`, whose well-known directory is `gcloud` rather than
/// `.config/gcloud`.
fn native_vector_adc_default() -> String {
    let config = if cfg!(windows) {
        Path::new(ADC_VECTOR_HOME).join("gcloud")
    } else {
        Path::new(ADC_VECTOR_HOME).join(".config").join("gcloud")
    };
    config.join(ADC_FILE_NAME).to_string_lossy().into_owned()
}

/// Build the replay environment and file fixture for one provider vector.
/// Frozen default-home ADC cases pin `HOME`; on Windows the resolver uses
/// `APPDATA` instead, so replay maps that root across before constructing
/// the native path it expects to exist.
fn resolution_env_and_files(resolution: &Value) -> (MapEnv, MapFileExists) {
    let mut pairs: Vec<(String, String)> = resolution["env"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, value)| (key.clone(), value.as_str().unwrap_or_default().to_owned()))
        .collect();
    let frozen_default_home = pairs
        .iter()
        .any(|(key, value)| key == "HOME" && value == ADC_VECTOR_HOME);
    if cfg!(windows) && frozen_default_home && !pairs.iter().any(|(key, _)| key == "APPDATA") {
        pairs.push((String::from("APPDATA"), String::from(ADC_VECTOR_HOME)));
    }

    let native_default = native_vector_adc_default();
    let files = resolution["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|path| path.as_str())
        .map(|path| {
            if path == ADC_VECTOR_DEFAULT {
                native_default.clone()
            } else {
                path.to_owned()
            }
        });
    (MapEnv::new(pairs), MapFileExists::new(files))
}

fn http() -> Arc<HttpClient> {
    Arc::new(HttpClient::new(HttpClientConfig::default()))
}

fn empty_env() -> Arc<dyn Env> {
    Arc::new(MapEnv::new([]))
}

fn no_files() -> Arc<dyn FileRead> {
    Arc::new(NoFileRead)
}

fn offline_providers() -> Vec<SpecProvider> {
    builtin_providers(
        &http(),
        &empty_env(),
        &no_files(),
        &ovo_ai::auth::system_clock(),
    )
    .unwrap_or_else(|e| panic!("providers: {e}"))
}

fn credential(value: &Value) -> Option<ApiKeyCredential> {
    value.as_object().map(|object| ApiKeyCredential {
        key: object
            .get("key")
            .and_then(Value::as_str)
            .map(|key| secrecy::SecretString::from(key.to_owned())),
        env: object.get("env").and_then(Value::as_object).cloned(),
    })
}

/// An `AuthResult` as pi's resolver returns it.
fn recorded_auth(result: Option<&AuthResult>) -> Value {
    let Some(result) = result else {
        return Value::Null;
    };
    let mut auth = Map::new();
    if let Some(key) = &result.auth.api_key {
        auth.insert(
            "apiKey".into(),
            Value::from(secrecy::ExposeSecret::expose_secret(key).to_owned()),
        );
    }
    if let Some(headers) = &result.auth.headers {
        auth.insert("headers".into(), Value::Object(headers.clone()));
    }
    let mut recorded = Map::new();
    recorded.insert("auth".into(), Value::Object(auth));
    if let Some(env) = &result.env {
        recorded.insert("env".into(), Value::Object(env.clone()));
    }
    if let Some(source) = &result.source {
        recorded.insert("source".into(), Value::from(source.clone()));
    }
    Value::Object(recorded)
}

/// The frozen ADC home fixture is replayed at the path shape the host
/// platform's resolver constructs.
#[test]
fn adc_vector_fixture_paths_are_platform_native() {
    let path = native_vector_adc_default();
    if cfg!(windows) {
        assert!(
            path.ends_with("\\gcloud\\application_default_credentials.json"),
            "Windows ADC fixture path: {path}"
        );
        assert!(
            !path.contains(".config"),
            "Windows ADC fixture path: {path}"
        );
    } else {
        assert_eq!(path, ADC_VECTOR_DEFAULT);
    }
}

/// parity: AI-PROVIDERS-ALL
#[tokio::test]
async fn static_chat_inventory() {
    let providers = offline_providers();
    let cases = vectors();
    let ids: Vec<&str> = providers.iter().map(Provider::id).collect();
    let wanted: Vec<&str> = cases
        .iter()
        .filter_map(|case| case["id"].as_str())
        .collect();
    assert_eq!(ids, wanted, "provider order");
    for (provider, case) in providers.iter().zip(&cases) {
        let id = provider.id();
        assert_eq!(provider.name(), case["name"], "{id}: name");
        assert_eq!(
            provider.base_url(),
            case["baseUrl"].as_str(),
            "{id}: baseUrl"
        );
        assert_eq!(
            provider.headers(),
            case["headers"].as_object(),
            "{id}: headers"
        );
        let auth = provider.auth();
        assert_eq!(
            auth.api_key.as_ref().map(|auth| auth.name.as_str()),
            case["apiKeyAuth"].as_str(),
            "{id}: API key auth"
        );
        if id == "openai-codex" {
            assert_eq!(
                auth.oauth.as_ref().map(|auth| auth.name.as_str()),
                case["oauth"].as_str(),
                "{id}: OAuth"
            );
        } else {
            // Other providers' OAuth sign-in flows arrive with their own
            // milestone; their API-key registrations remain the production surface.
            assert!(auth.oauth.is_none(), "{id}: oauth before its flow lands");
        }
        let models = provider.get_models();
        let catalog = ovo_ai::catalog::models(id, ModelType::Chat)
            .unwrap_or_else(|e| panic!("{id}: catalog: {e}"));
        let catalog_ids: Vec<&str> = catalog.iter().map(|model| model_ids(model).1).collect();
        let model_ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(model_ids, catalog_ids, "{id}: chat models");
    }
    replay_api_requests(&providers).await;
    replay_opencode_session_headers(&providers).await;
    replay_opencode_cancellation(&providers).await;
    offline_catalog_error_is_model_source();
    unknown_api_dispatch_errors_without_http(&providers).await;
    transport_failure_errors_the_stream(&providers).await;
}

/// parity: AI-AUTH-APIKEY
/// Static key-backed providers resolve pinned aliases in pi's order; a
/// request key enters the same resolution ahead of the stored credential.
#[tokio::test]
async fn static_chat_credentials() {
    let providers = offline_providers();
    let cases = vectors();
    let ids: Vec<&str> = providers.iter().map(Provider::id).collect();
    let wanted: Vec<&str> = cases
        .iter()
        .filter_map(|case| case["id"].as_str())
        .collect();
    assert_eq!(ids, wanted, "provider order");
    for (provider, case) in providers.iter().zip(&cases) {
        let id = provider.id();
        let Some(api_key) = provider.auth().api_key.as_ref() else {
            assert!(
                case["resolutions"].as_array().is_none_or(Vec::is_empty),
                "{id}: OAuth-only provider has API-key cases"
            );
            continue;
        };
        for resolution in case["resolutions"].as_array().into_iter().flatten() {
            let name = resolution["name"].as_str().unwrap_or("?");
            let (env, files) = resolution_env_and_files(resolution);
            let stored = credential(&resolution["credential"]);
            let result = (api_key.resolve)(ovo_ai::auth::resolve::ApiKeyResolveInput {
                credential: stored.as_ref(),
                env: &env,
                file_exists: &files,
                signal: &tokio_util::sync::CancellationToken::new(),
            })
            .await;
            if matches!(name, "federation" | "federation-with-optional-ids") {
                // The workload-identity token exchange is M5 — only
                // federation variables resolve to no auth.
                assert!(
                    matches!(result, Ok(None)),
                    "{id}/{name}: federation resolves None (M5)"
                );
                continue;
            }
            let got = match result {
                Ok(resolved) => recorded_auth(resolved.as_ref()),
                Err(error) => panic!("{id}/{name}: resolve: {error}"),
            };
            assert!(
                js_value_eq(&got, &resolution["result"]),
                "{id}/{name}\n  got:  {got}\n  want: {}",
                resolution["result"]
            );
        }
    }
    unconfigured_and_denied_store_error_through_models(&providers).await;
    request_key_beats_stored_through_models().await;
}

/// A `CredentialStore` whose reads and writes fail, as a store the
/// process may not access does.
struct DenyStore;

impl CredentialStore for DenyStore {
    fn read<'a>(
        &'a self,
        _id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "permission denied",
            ))
        })
    }
    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "permission denied",
            ))
        })
    }
    fn mutate<'a>(
        &'a self,
        _id: &'a str,
        _f: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "permission denied",
            ))
        })
    }
    fn delete<'a>(
        &'a self,
        _id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async {
            Err(AuthError::models(
                ModelsErrorCode::Auth,
                "permission denied",
            ))
        })
    }
}

/// `Provider is not configured` when nothing supplies a key, and a store
/// failure reaches the caller instead of silently falling back to the
/// ambient key — pi's `readCredential` wrap.
async fn unconfigured_and_denied_store_error_through_models(providers: &[SpecProvider]) {
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let groq_model_id = providers
        .iter()
        .find(|provider| provider.id() == "groq")
        .and_then(|provider| provider.get_models().first().map(|model| model.id.clone()))
        .unwrap_or_else(|| panic!("groq model"));

    {
        let mut create = CreateModelsOptions::default();
        create.env = Some(empty_env());
        create.file_read = Some(no_files());
        let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
        let model = models
            .get_model("groq", &groq_model_id)
            .unwrap_or_else(|| panic!("groq model registered"));
        let message = models.stream(&model, &context, None).result().await;
        assert_eq!(message.stop_reason, StopReason::Error, "unconfigured stop");
        assert!(
            message
                .error_message
                .as_deref()
                .unwrap_or_default()
                .contains("Provider is not configured: groq"),
            "unconfigured message: {}",
            message.error_message.unwrap_or_default()
        );
    }

    {
        let mut create = CreateModelsOptions::default();
        create.env = Some(Arc::new(MapEnv::new([(
            String::from("GROQ_API_KEY"),
            String::from("ambient-key"),
        )])));
        create.file_read = Some(no_files());
        create.credentials = Some(Arc::new(DenyStore));
        let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
        let server = serve_sse().await;
        let mut model = models
            .get_model("groq", &groq_model_id)
            .unwrap_or_else(|| panic!("groq model registered"));
        // Rebase onto the local mock so a regression that falls through to
        // the ambient key fails here without contacting the live endpoint.
        model.base_url = server.uri();
        let message = models.stream(&model, &context, None).result().await;
        assert_eq!(message.stop_reason, StopReason::Error, "denied store stop");
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains("Credential store read failed for groq"),
            "denied store surfaces the store wrap: {error}"
        );
        assert!(
            error.contains("permission denied"),
            "denied store keeps the store cause: {error}"
        );
        let requests = server.received_requests().await.unwrap_or_default();
        assert!(
            requests.is_empty(),
            "denied store produced HTTP — resolution fell through to the ambient key"
        );
    }
}

/// A per-request key enters `Models` resolution ahead of the stored
/// credential.
async fn request_key_beats_stored_through_models() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    credentials
        .modify(
            "qwen-token-plan",
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(String::from("stored"))),
                        env: None,
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("store qwen credential: {error}"));
    let mut create = CreateModelsOptions::default();
    create.credentials = Some(credentials);
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let auth = models
        .get_auth(
            ovo_ai::models::ProviderOrModel::Id("qwen-token-plan"),
            &ovo_ai::auth::resolve::AuthResolutionOverrides {
                api_key: Some(secrecy::SecretString::from(String::from("request"))),
                env: None,
                signal: None,
                min_oauth_validity_ms: None,
            },
        )
        .await
        .unwrap_or_else(|error| panic!("qwen request auth: {error}"))
        .unwrap_or_else(|| panic!("qwen request auth missing"));
    assert_eq!(
        auth.auth
            .api_key
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret),
        Some("request"),
        "request key beats stored key"
    );
}

/// Offline catalog lookups fail as `model_source`, not a panic or a
/// wrong code.
fn offline_catalog_error_is_model_source() {
    let error = ovo_ai::catalog::models("ghost", ModelType::Chat)
        .err()
        .unwrap_or_else(|| panic!("unknown catalog errors"));
    assert_eq!(error.code, ModelsErrorCode::ModelSource, "catalog code");
}

/// `apiFor` upstream is `single ?? byApi?.[model.api]`: a by-api provider
/// fails an unmapped API on the stream before any HTTP, while a
/// single-dispatch provider routes every model to its one implementation.
async fn unknown_api_dispatch_errors_without_http(providers: &[SpecProvider]) {
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let context = normalize_context(&context);
    let unmapped = async |provider_id: &str| -> (ovo_ai::types::message::AssistantMessage, usize) {
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{provider_id}: provider"));
        let server = serve_sse().await;
        let mut model = provider
            .get_models()
            .first()
            .unwrap_or_else(|| panic!("{provider_id}: model"))
            .clone();
        model.api = Api::from("unmapped-api");
        model.base_url = server.uri();
        let mut options = StreamOptions::default();
        options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
        options.max_retries = Some(0);
        let message = provider
            .stream(&model, context.clone(), options)
            .result()
            .await;
        let count = server.received_requests().await.unwrap_or_default().len();
        (message, count)
    };

    let (message, count) = unmapped("fireworks").await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "fireworks: unmapped api stop"
    );
    assert!(
        message
            .error_message
            .as_deref()
            .unwrap_or_default()
            .contains("no API implementation"),
        "fireworks: unmapped api message: {}",
        message.error_message.unwrap_or_default()
    );
    assert_eq!(count, 0, "fireworks: unmapped api produced HTTP");

    let (single_message, single_count) = unmapped("deepseek").await;
    assert_eq!(
        single_message.stop_reason,
        StopReason::Stop,
        "deepseek: single dispatch routes the unmapped api: {}",
        single_message.error_message.unwrap_or_default()
    );
    assert_eq!(single_count, 1, "deepseek: single dispatch sent");
}

/// A transport failure surfaces as a stream error, not a panic or a hang:
/// an owned loopback listener accepts the connection and closes it without
/// a response, so the stream reports the error the client produces for a
/// channel closed mid-request.
async fn transport_failure_errors_the_stream(providers: &[SpecProvider]) {
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let context = normalize_context(&context);
    let provider = providers
        .iter()
        .find(|provider| provider.id() == "deepseek")
        .unwrap_or_else(|| panic!("deepseek: provider"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind loopback: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("listener addr: {e}"));
    // The accept count is causal evidence: the stream error is the result of
    // this close, so once the error surfaces the accept has happened.
    let accept_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counting = Arc::clone(&accept_count);
    tokio::spawn(async move {
        use tokio::io::AsyncReadExt as _;
        while let Ok((mut socket, _)) = listener.accept().await {
            counting.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Consume the whole request — head plus the content-length body —
            // so nothing unread remains at close and the client sees a clean
            // EOF rather than a reset; then close without a response.
            let mut received = Vec::new();
            let mut buf = [0u8; 4096];
            let needed = loop {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break 0,
                    Ok(n) => {
                        received.extend_from_slice(&buf[..n]);
                        if let Some(pos) = received.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&received[..pos]).to_lowercase();
                            let len = head
                                .lines()
                                .find_map(|line| {
                                    line.strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            break pos + 4 + len;
                        }
                        if received.len() >= 65536 {
                            break 0;
                        }
                    }
                }
            };
            while received.len() < needed {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => received.extend_from_slice(&buf[..n]),
                }
            }
            drop(socket);
        }
    });
    let mut model = provider
        .get_models()
        .first()
        .unwrap_or_else(|| panic!("deepseek: model"))
        .clone();
    model.base_url = format!("http://{addr}");
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
    options.max_retries = Some(0);
    let message = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        provider.stream(&model, context, options).result(),
    )
    .await
    .unwrap_or_else(|_| panic!("transport failure hangs"));
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "transport failure stop"
    );
    let error = message.error_message.unwrap_or_default();
    assert_eq!(
        error, "HTTP request failed: connection closed before message completed",
        "transport failure reports the closed connection"
    );
    assert!(
        accept_count.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "listener accepted the connection"
    );
}

/// pi runs `transformHeaders` last over the merged request headers, so the
/// transform input already carries headers set only on the model.
#[tokio::test]
async fn models_transform_headers_receive_model_headers() {
    let mut create = CreateModelsOptions::default();
    create.env = Some(empty_env());
    create.file_read = Some(no_files());
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let server = serve_sse().await;
    let mut model = models
        .get_models(Some("opencode"))
        .into_iter()
        .find(|model| model.api.as_str() == "openai-completions")
        .unwrap_or_else(|| panic!("opencode completions model"));
    model.base_url = server.uri();
    let mut headers = model.headers.clone().unwrap_or_default();
    headers.insert(String::from("x-model-only"), Value::from("yes"));
    model.headers = Some(headers);
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recording = Arc::clone(&seen);
    let transform: ovo_ai::options::TransformHeaders = Arc::new(move |input| {
        let recording = Arc::clone(&recording);
        Box::pin(async move {
            recording
                .lock()
                .unwrap_or_else(|e| panic!("transform recording: {e}"))
                .push(input.clone());
            Ok(input)
        })
    });
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
    options.max_retries = Some(0);
    options.transform_headers = Some(transform);
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let message = models
        .stream(&model, &context, Some(options))
        .result()
        .await;
    assert!(
        message.error_message.is_none(),
        "transform stream: {}",
        message.error_message.unwrap_or_default()
    );
    let inputs = seen
        .lock()
        .unwrap_or_else(|e| panic!("recording: {e}"))
        .clone();
    assert_eq!(inputs.len(), 1, "transform ran once");
    assert_eq!(
        inputs[0].get("x-model-only"),
        Some(&Value::from("yes")),
        "transform receives headers set only on the model: {:?}",
        inputs[0]
    );
}

/// A fixed successful openai-completions response. API-dispatch replays only
/// inspect the request; non-completions adapters may report this body as a
/// stream error after it arrives.
async fn serve_sse() -> MockServer {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
        "\n",
        "data: [DONE]\n",
        "\n"
    );
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;
    server
}

fn opencode_stream_options(value: &Value) -> StreamOptions {
    let mut options = StreamOptions::default();
    if let Some(key) = value["apiKey"].as_str() {
        options.api_key = Some(secrecy::SecretString::from(String::from(key)));
    }
    if let Some(retries) = value["maxRetries"].as_u64() {
        options.max_retries =
            Some(u32::try_from(retries).unwrap_or_else(|e| panic!("maxRetries {retries}: {e}")));
    }
    if let Some(session_id) = value["sessionId"].as_str() {
        options.session_id = Some(String::from(session_id));
    }
    if let Some(cache_retention) = value.get("cacheRetention") {
        options.cache_retention = serde_json::from_value(cache_retention.clone())
            .unwrap_or_else(|e| panic!("cacheRetention: {e}"));
    }
    options.headers = value["headers"].as_object().cloned();
    options
}

/// Application-level headers in the same shape the generator records. The
/// transport's machine-dependent or connection-specific headers are outside
/// the adapter behavior being compared.
fn recorded_request_headers(request: &wiremock::Request) -> Map<String, Value> {
    let mut headers = Map::new();
    for name in request.headers.keys() {
        let name = name.as_str();
        let values: Vec<String> = request
            .headers
            .get_all(name)
            .iter()
            .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned())
            .collect();
        let value = values.join(",");
        if name.starts_with("x-stainless-")
            || matches!(
                name,
                "accept-encoding" | "connection" | "content-length" | "host"
            )
            || (name == "user-agent" && value.starts_with("ovo/"))
        {
            continue;
        }
        headers.insert(String::from(name), Value::from(value));
    }
    headers
}

/// Rebase a catalog model URL onto the local server while keeping its
/// upstream path prefix, so the request path can be compared byte-for-byte.
/// Vertex's template base is not a custom base upstream: an API key uses the
/// global express endpoint, whose shape the local root reproduces.
fn local_model_base_url(server: &MockServer, base_url: &str, provider: &str) -> String {
    if provider == "google-vertex" {
        return server.uri();
    }
    let authority = base_url
        .split_once("://")
        .unwrap_or_else(|| panic!("{provider}: baseUrl {base_url} has no scheme"))
        .1;
    let path = authority.find('/').map_or("", |index| &authority[index..]);
    format!("{}{path}", server.uri())
}

fn captured_api_options(provider: &str, value: &Value) -> StreamOptions {
    let mut options = StreamOptions::default();
    let api_key = if provider == "openai-codex" {
        // generate-providers.ts forces SSE when capturing this HTTP route.
        options.transport = Some(ovo_ai::options::Transport::Sse);
        assert!(
            value.get("apiKey").is_none(),
            "openai-codex recorded its bearer credential"
        );
        super::codex::token("synthetic")
    } else {
        String::from(
            value["apiKey"]
                .as_str()
                .unwrap_or_else(|| panic!("captured options apiKey")),
        )
    };
    options.api_key = Some(secrecy::SecretString::from(api_key));
    let max_retries = value["maxRetries"]
        .as_u64()
        .unwrap_or_else(|| panic!("captured options maxRetries"));
    options.max_retries =
        Some(u32::try_from(max_retries).unwrap_or_else(|e| panic!("captured maxRetries: {e}")));
    options
}

fn codex_credential(access: String, expires: f64) -> Credential {
    Credential::OAuth(OAuthCredential {
        access: access.into(),
        refresh: "refresh".into(),
        expires,
        extra: Map::new(),
        key_order: vec![],
    })
}

/// parity: AI-API-CODEX
/// Production dispatch reads the current stored OAuth credential on every
/// turn. Unusable credentials must not reach the model endpoint.
#[tokio::test]
async fn codex_uses_current_oauth() {
    const ID: &str = "openai-codex";
    const FUTURE: f64 = 4_102_444_800_000.0;
    let sse = [
        r#"data: {"type":"response.completed","response":{"id":"resp","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}"#,
        "",
        "",
    ]
    .join("\n");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;
    let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let mut create = CreateModelsOptions::default();
    create.env = Some(empty_env());
    create.file_read = Some(no_files());
    create.credentials = Some(Arc::clone(&store));
    // Fail HTTPS proxy selection locally for the expired grant. The
    // loopback model endpoint uses HTTP and remains reachable.
    let mut config = HttpClientConfig::default();
    config.env = Some(Map::from_iter([(
        "HTTPS_PROXY".into(),
        json!("invalid://offline"),
    )]));
    let models = builtin_models(create, &Arc::new(HttpClient::new(config)))
        .unwrap_or_else(|e| panic!("models: {e}"));
    let mut model = models
        .get_model(ID, "gpt-5.6-luna")
        .unwrap_or_else(|| panic!("codex model"));
    model.base_url = format!("{}/backend-api", server.uri());
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let mut options = StreamOptions::default();
    options.api_key = Some(secrecy::SecretString::from(String::from("caller-key")));
    options.max_retries = Some(0);
    // The SSE-only scripted server cannot upgrade; transport is not the subject.
    options.transport = Some(ovo_ai::options::Transport::Sse);

    let requests_before = server.received_requests().await.unwrap_or_default().len();
    for (credential, expected) in [
        (None, "Provider is not configured: openai-codex"),
        (
            Some(Credential::ApiKey(ApiKeyCredential {
                key: Some("wrong".into()),
                env: None,
            })),
            "Provider is not configured: openai-codex",
        ),
        (
            Some(codex_credential(String::from("expired"), 0.0)),
            "OAuth refresh failed for openai-codex",
        ),
        // Upstream checks only expiry: an empty but unexpired access
        // token resolves, and the API layer rejects the empty bearer
        // before any request leaves.
        (
            Some(codex_credential(String::new(), FUTURE)),
            "No API key for provider: openai-codex",
        ),
    ] {
        if let Some(credential) = credential {
            models.login(ID, credential).await.unwrap();
        }
        let message = models
            .complete(&model, &context, Some(options.clone()))
            .await;
        assert_eq!(message.stop_reason, StopReason::Error);
        assert_eq!(message.error_message.as_deref(), Some(expected));
    }
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        requests_before,
        "missing/wrong/stale credentials produced HTTP"
    );

    for access in [
        super::codex::token("first-account"),
        super::codex::token("second-account"),
    ] {
        models
            .login(ID, codex_credential(access, FUTURE))
            .await
            .unwrap();
        let message = models
            .complete(&model, &context, Some(options.clone()))
            .await;
        assert_eq!(
            message.stop_reason,
            StopReason::Stop,
            "completion failed: {}",
            message.error_message.unwrap_or_default()
        );
    }
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2, "successful credential rotations");
    for (request, account) in requests.iter().zip(["first-account", "second-account"]) {
        let expected = format!("Bearer {}", super::codex::token(account));
        assert_eq!(
            request.headers["authorization"].to_str().unwrap_or(""),
            expected,
            "request did not use the current OAuth access token"
        );
        assert_eq!(
            request.headers["chatgpt-account-id"].to_str().unwrap_or(""),
            account,
            "request did not use the current OAuth account"
        );
    }
}

/// One captured request per API proves each factory wires the protocol pi
/// declares: the path of an Anthropic, Responses, Completions, Gemini, or
/// Vertex endpoint differs before any response semantics enter.
async fn replay_api_requests(providers: &[SpecProvider]) {
    for case in vectors() {
        let provider_id = case["id"].as_str().unwrap_or("?");
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{provider_id}: provider"));
        // Azure resolves its deployment-specific endpoint at stream time;
        // AI-API-AZURE proves both dispatches, so the generator pins no
        // static capture for it.
        if matches!(provider_id, "azure" | "amazon-bedrock") {
            assert!(
                case["apiRequests"].is_null(),
                "{provider_id}: no static API capture"
            );
            continue;
        }
        let request_cases = &case["apiRequests"];
        let captures: Vec<&Value> = request_cases["cases"]
            .as_array()
            .into_iter()
            .flatten()
            .collect();
        assert!(!captures.is_empty(), "{provider_id}: no API requests");
        let mut capture_apis: Vec<&str> = captures
            .iter()
            .filter_map(|capture| capture["api"].as_str())
            .collect();
        capture_apis.sort_unstable();
        let provider_models = provider.get_models();
        let mut model_apis: Vec<&str> = provider_models
            .iter()
            .map(|model| model.api.as_str())
            .collect();
        model_apis.sort_unstable();
        model_apis.dedup();
        assert_eq!(capture_apis, model_apis, "{provider_id}: captured APIs");
        for capture in captures {
            let api = capture["api"].as_str().unwrap_or("?");
            let model_id = capture["modelId"].as_str().unwrap_or("?");
            let server = serve_sse().await;
            let mut model = provider
                .get_models()
                .iter()
                .find(|model| model.id == model_id)
                .unwrap_or_else(|| panic!("{provider_id}/{api}: model {model_id}"))
                .clone();
            assert_eq!(
                capture["baseUrl"].as_str(),
                Some(model.base_url.as_str()),
                "{provider_id}/{api}: model baseUrl"
            );
            assert_eq!(
                capture["api"].as_str(),
                Some(model.api.as_str()),
                "{provider_id}/{api}: model api"
            );
            let base_url = capture["baseUrl"]
                .as_str()
                .unwrap_or_else(|| panic!("{provider_id}/{api}: captured baseUrl"));
            model.base_url = local_model_base_url(&server, base_url, provider_id);
            let context: Context = serde_json::from_value(request_cases["context"].clone())
                .unwrap_or_else(|e| panic!("{provider_id}/{api}: context: {e}"));
            let stream = provider.stream(
                &model,
                normalize_context(&context),
                captured_api_options(provider_id, &request_cases["options"]),
            );
            // The response is only a local double. A non-matching protocol may
            // report it as a stream error; the already-captured request is the
            // behavior under test.
            let _ = stream.result().await;
            let requests = server.received_requests().await.unwrap_or_default();
            assert_eq!(
                requests.len(),
                1,
                "{provider_id}/{api}: request count for {model_id}"
            );
            let request = &requests[0];
            assert_eq!(
                request.method.as_str(),
                capture["method"].as_str().unwrap_or("?"),
                "{provider_id}/{api}: method"
            );
            let path = request.url.query().map_or_else(
                || request.url.path().to_owned(),
                |query| format!("{}?{query}", request.url.path()),
            );
            assert_eq!(
                path,
                capture["path"].as_str().unwrap_or("?"),
                "{provider_id}/{api}: path"
            );
        }
    }
}

/// One captured OpenCode-session call through the surface the capture
/// names: provider or Models, stream or stream-simple.
async fn opencode_invoke(
    provider: &SpecProvider,
    models: &Arc<Models>,
    model: &Model,
    context: &Context,
    capture: &Value,
) -> ovo_ai::types::message::AssistantMessage {
    let options = opencode_stream_options(&capture["options"]);
    match (capture["via"].as_str(), capture["method"].as_str()) {
        (Some("provider"), Some("stream")) => {
            provider
                .stream(model, normalize_context(context), options)
                .result()
                .await
        }
        (Some("provider"), Some("streamSimple")) => {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            provider
                .stream_simple(model, normalize_context(context), simple)
                .result()
                .await
        }
        (Some("models"), Some("stream")) => {
            models.stream(model, context, Some(options)).result().await
        }
        (Some("models"), Some("streamSimple")) => {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options;
            models
                .stream_simple(model, context, Some(simple))
                .result()
                .await
        }
        (via, method) => panic!("unknown capture surface {via:?}/{method:?}"),
    }
}

/// `opencode-headers.js` and the Models header merge, replayed against
/// pi's captured wire for every declared `OpenCode` API: exactly one
/// `x-opencode-session` from a non-empty `sessionId` on both request
/// methods, a caller-set key of any case wins even when `null`, and at
/// the Models level the model's own headers sit above the generated
/// session but below explicit request headers.
async fn replay_opencode_session_headers(providers: &[SpecProvider]) {
    let mut create = CreateModelsOptions::default();
    create.env = Some(empty_env());
    create.file_read = Some(no_files());
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    for case in vectors()
        .iter()
        .filter(|case| !case["openCodeHeaders"].is_null())
    {
        let provider_id = case["id"].as_str().unwrap_or("?");
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{provider_id}: provider"));
        let headers_case = &case["openCodeHeaders"];
        let context: Context = serde_json::from_value(headers_case["context"].clone())
            .unwrap_or_else(|e| panic!("{provider_id}: context: {e}"));
        let captures: Vec<&Value> = headers_case["cases"]
            .as_array()
            .into_iter()
            .flatten()
            .collect();
        let capture_names: Vec<&str> = captures
            .iter()
            .filter_map(|capture| capture["name"].as_str())
            .collect();
        assert_eq!(
            capture_names.len(),
            24,
            "{provider_id}: OpenCode header cases: {capture_names:?}"
        );
        for capture in captures {
            let name = capture["name"].as_str().unwrap_or("?");
            let model_id = capture["modelId"].as_str().unwrap_or("?");
            let api = capture["modelApi"].as_str().unwrap_or("?");
            let server = serve_sse().await;
            let mut model = provider
                .get_models()
                .iter()
                .find(|model| model.id == model_id)
                .unwrap_or_else(|| panic!("{provider_id}/{name}: model {model_id}"))
                .clone();
            assert_eq!(model.api.as_str(), api, "{provider_id}/{name}: catalog api");
            let base_url = model.base_url.clone();
            model.base_url = local_model_base_url(&server, &base_url, provider_id);
            if let Some(model_headers) = capture["modelHeaders"].as_object() {
                model.headers = Some(model_headers.clone());
            }
            let completions = api == "openai-completions";
            // Repeat the same call: the wrapper is stateless, so no repeat may
            // duplicate the session header.
            for attempt in 0..2 {
                let message = opencode_invoke(provider, &models, &model, &context, capture).await;
                if completions {
                    assert!(
                        message.error_message.is_none(),
                        "{provider_id}/{name}/{attempt}: {}",
                        message.error_message.unwrap_or_default()
                    );
                }
            }
            let requests = server.received_requests().await.unwrap_or_default();
            assert_eq!(requests.len(), 2, "{provider_id}/{name}: request count");
            let want = capture["requestHeaders"]
                .as_object()
                .cloned()
                .unwrap_or_default();
            for (attempt, request) in requests.iter().enumerate() {
                if completions {
                    // The completions wire is byte-compared; the other adapters
                    // carry SDK telemetry outside this behavior (their own API
                    // vectors own it), so they compare the session header only.
                    let got = recorded_request_headers(request);
                    assert_eq!(got, want, "{provider_id}/{name}/{attempt}: request headers");
                }
                let session_values: Vec<String> = request
                    .headers
                    .get_all("x-opencode-session")
                    .iter()
                    .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned())
                    .collect();
                let wanted: Vec<&str> = want
                    .get("x-opencode-session")
                    .and_then(Value::as_str)
                    .into_iter()
                    .collect();
                assert_eq!(
                    session_values, wanted,
                    "{provider_id}/{name}/{attempt}: x-opencode-session values"
                );
            }
        }
    }
}

/// Cancellation reaches the wrapped adapter unchanged: a token cancelled
/// before either `OpenCode` request method starts produces no HTTP request.
async fn replay_opencode_cancellation(providers: &[SpecProvider]) {
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let context = normalize_context(&context);
    for provider_id in ["opencode", "opencode-go"] {
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{provider_id}: provider"));
        let mut model = provider
            .get_models()
            .iter()
            .find(|model| model.api.as_str() == "openai-completions")
            .unwrap_or_else(|| panic!("{provider_id}: completions model"))
            .clone();
        for method in ["stream", "streamSimple"] {
            let server = serve_sse().await;
            model.base_url = server.uri();
            let mut options = StreamOptions::default();
            options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
            options.max_retries = Some(0);
            options.session_id = Some(String::from("conversation-1"));
            let signal = tokio_util::sync::CancellationToken::new();
            signal.cancel();
            options.signal = Some(signal);
            let stream = match method {
                "stream" => provider.stream(&model, context.clone(), options),
                "streamSimple" => {
                    let mut simple = SimpleStreamOptions::default();
                    simple.base = options;
                    provider.stream_simple(&model, context.clone(), simple)
                }
                other => panic!("{provider_id}: unknown method {other}"),
            };
            let message = stream.result().await;
            assert_eq!(
                message.stop_reason,
                StopReason::Aborted,
                "{provider_id}/{method}: stop reason"
            );
            let requests = server.received_requests().await.unwrap_or_default();
            assert!(
                requests.is_empty(),
                "{provider_id}/{method}: cancellation before send produced HTTP"
            );
        }
    }
}

/// Every protocol a built-in provider serves dispatches to its adapter: a
/// request without a key fails in the adapter, not in dispatch.
#[tokio::test]
async fn builtin_providers_dispatch_every_api() {
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    for provider in offline_providers() {
        let id = provider.id().to_owned();
        let mut apis: Vec<String> = Vec::new();
        for model in provider.get_models().iter() {
            let api = model.api.as_str().to_owned();
            if apis.contains(&api) {
                continue;
            }
            let mut stream =
                provider.stream(model, normalize_context(&context), StreamOptions::default());
            let mut error = None;
            while let Some(event) = stream.next().await {
                if let AssistantMessageEvent::Error { error_message, .. } = event {
                    error = Some(error_message);
                }
            }
            // Vertex reaches its adapter too: keyless ADC resolution
            // fails on the missing project before any key check — pi's
            // own error text.
            let expected = if id == "amazon-bedrock" {
                String::from("Could not load credentials from any providers")
            } else if id == "google-vertex" {
                String::from(
                    "Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT/GCLOUD_PROJECT or pass project in options.",
                )
            } else if id == "azure" && api == "openai-completions" {
                // The provider wrapper resolves the endpoint before the
                // ordinary adapter's key check, exactly like upstream's
                // lazy setup.
                String::from(
                    "Azure OpenAI base URL is required. Set AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME, or pass azureBaseUrl, azureResourceName, or model.baseUrl.",
                )
            } else {
                format!("No API key for provider: {id}")
            };
            assert_eq!(error.as_deref(), Some(expected.as_str()), "{id}/{api}");
            apis.push(api);
        }
        let expected: &[&str] = match id.as_str() {
            "amazon-bedrock" => &["bedrock-converse-stream"],
            "anthropic" | "minimax" | "minimax-cn" | "vercel-ai-gateway" => &["anthropic-messages"],
            "google" => &["google-generative-ai"],
            "google-vertex" => &["google-vertex"],
            "mistral" => &["mistral-conversations"],
            "meta" | "openai" | "xai" => &["openai-responses"],
            "openai-codex" => &["openai-codex-responses"],
            "fireworks" | "openrouter" => &["anthropic-messages", "openai-completions"],
            "cloudflare-ai-gateway" | "github-copilot" => &[
                "anthropic-messages",
                "openai-completions",
                "openai-responses",
            ],
            "azure" => &["azure-openai-responses", "openai-completions"],
            "opencode" | "opencode-go" => &[
                "anthropic-messages",
                "google-generative-ai",
                "openai-completions",
                "openai-responses",
            ],
            _ => &["openai-completions"],
        };
        let mut sorted = apis.clone();
        sorted.sort();
        let mut wanted: Vec<String> = expected.iter().map(|api| (*api).to_owned()).collect();
        wanted.sort();
        assert_eq!(sorted, wanted, "{id}: protocols");
    }
}

/// parity: AI-API-AZURE
/// Azure dispatches each catalog API to its own route: Responses carries
/// `api-key` and the api-version query, while Chat Completions remains the
/// ordinary bearer-token adapter after the provider wrapper resolves the
/// endpoint.
#[tokio::test]
async fn azure_dispatches_both_apis() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let responses_sse = [
        "event: response.completed",
        r#"data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[]}}"#,
        "",
        "",
    ]
    .join("\n");
    Mock::given(method("POST"))
        .and(path("/openai/v1/responses"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(responses_sse),
        )
        .mount(&server)
        .await;
    let completions_sse = [
        r#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":0,"model":"deepseek-v4-pro","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        "",
        "data: [DONE]",
        "",
        "",
    ]
    .join("\n");
    Mock::given(method("POST"))
        .and(path("/openai/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(completions_sse),
        )
        .mount(&server)
        .await;

    let env: Arc<dyn Env> = Arc::new(MapEnv::new([(
        String::from("AZURE_OPENAI_BASE_URL"),
        format!("{}/openai/v1", server.uri()),
    )]));
    let provider =
        ovo_ai::providers::azure(&http(), &env).unwrap_or_else(|e| panic!("azure provider: {e}"));
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    for (model_id, api) in [
        ("gpt-4o-mini", "azure-openai-responses"),
        ("deepseek-v4-pro", "openai-completions"),
    ] {
        let models = provider.get_models();
        let model = models
            .iter()
            .find(|model| model.id == model_id)
            .unwrap_or_else(|| panic!("missing {model_id}"));
        assert_eq!(model.api.as_str(), api);
        let mut options = StreamOptions::default();
        options.api_key = Some(secrecy::SecretString::from(String::from("azure-key")));
        options.max_retries = Some(0);
        let mut stream = provider.stream(model, normalize_context(&context), options);
        while stream.next().await.is_some() {}
        let message = stream.result().await;
        assert_ne!(
            message.stop_reason,
            StopReason::Error,
            "{model_id}: {}",
            message.error_message.unwrap_or_default()
        );
    }

    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2);
    let responses = requests
        .iter()
        .find(|request| request.url.path() == "/openai/v1/responses")
        .unwrap_or_else(|| panic!("missing Responses request: {requests:?}"));
    assert_eq!(responses.url.query(), Some("api-version=v1"));
    assert_eq!(
        responses
            .headers
            .get("api-key")
            .map(wiremock::http::HeaderValue::as_bytes),
        Some(b"azure-key".as_slice())
    );
    assert!(!responses.headers.contains_key("authorization"));
    let completions = requests
        .iter()
        .find(|request| request.url.path() == "/openai/v1/chat/completions")
        .unwrap_or_else(|| panic!("missing Chat Completions request: {requests:?}"));
    assert_eq!(
        completions
            .headers
            .get("authorization")
            .map(wiremock::http::HeaderValue::as_bytes),
        Some(b"Bearer azure-key".as_slice())
    );
    assert!(!completions.headers.contains_key("api-key"));
}

/// The generated Azure catalog preserves the source `OpenAI` model's price
/// tiers (upstream `azure-models.test.ts`); runtime tier pricing remains out
/// of scope.
#[test]
fn azure_catalog_preserves_openai_price_tiers() {
    let azure = ovo_ai::catalog::models("azure", ModelType::Chat)
        .unwrap_or_else(|e| panic!("azure catalog: {e}"));
    let openai = ovo_ai::catalog::models("openai", ModelType::Chat)
        .unwrap_or_else(|e| panic!("openai catalog: {e}"));
    let azure_model = azure
        .iter()
        .find(|model| model_ids(model).1 == "gpt-6-sol")
        .unwrap_or_else(|| panic!("missing azure gpt-6-sol"));
    let openai_model = openai
        .iter()
        .find(|model| model_ids(model).1 == "gpt-6-sol")
        .unwrap_or_else(|| panic!("missing openai gpt-6-sol"));
    let azure_cost = serde_json::to_value(azure_model)
        .unwrap_or_else(|e| panic!("azure model: {e}"))["cost"]
        .clone();
    let openai_cost = serde_json::to_value(openai_model)
        .unwrap_or_else(|e| panic!("openai model: {e}"))["cost"]
        .clone();
    assert_eq!(azure_cost, openai_cost);
}

/// parity: AI-API-BEDROCK
#[cfg(feature = "bedrock")]
#[tokio::test]
async fn bedrock_auth_precedence() {
    let server = MockServer::start().await;
    let marker = format!("probe-{}", server.address().port());
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::new(MapEnv::new([
        ("AWS_BEARER_TOKEN_BEDROCK".into(), marker.clone()),
        ("AWS_PROFILE".into(), "profile".into()),
        ("AWS_ACCESS_KEY_ID".into(), "ambient-id".into()),
        ("AWS_SECRET_ACCESS_KEY".into(), "ambient-secret".into()),
    ])));
    let models = builtin_models(create, &http()).unwrap_or_else(|_| panic!("providers"));
    let mut model = models
        .get_model("amazon-bedrock", "us.anthropic.claude-opus-5-5")
        .unwrap_or_else(|| panic!("missing Bedrock model"));
    model.base_url = server.uri();
    let context =
        serde_json::from_value(json!({"messages":[{"role":"user","content":"hi","timestamp":0}]}))
            .unwrap_or_else(|_| panic!("context"));
    model.headers = Some(
        serde_json::from_value(json!({"X-Api-Key":marker})).unwrap_or_else(|_| panic!("headers")),
    );
    // Custom endpoints with bearer auth do not use a signing region, so an
    // ambient profile must not block them. Derived endpoints and SigV4 still
    // fail closed without a region or profile reader.
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&server)
        .await;
    let custom_bearer = models.stream(&model, &context, None).result().await;
    assert_eq!(custom_bearer.stop_reason, StopReason::Error);
    let initial = server.received_requests().await.unwrap_or_default();
    assert_eq!(initial.len(), 1);
    assert!(initial[0].headers["authorization"] == format!("Bearer {marker}"));

    let mut standard_model = model.clone();
    standard_model.base_url = "https://bedrock-runtime.us-east-1.amazonaws.com".into();
    let missing_standard = models
        .stream(&standard_model, &context, None)
        .result()
        .await;
    assert!(
        missing_standard
            .error_message
            .as_deref()
            .is_some_and(|s| s.contains("region"))
    );

    let mut sigv4_create = CreateModelsOptions::default();
    sigv4_create.env = Some(Arc::new(MapEnv::new([
        ("AWS_PROFILE".into(), "profile".into()),
        ("AWS_ACCESS_KEY_ID".into(), "ambient-id".into()),
        ("AWS_SECRET_ACCESS_KEY".into(), "ambient-secret".into()),
    ])));
    let sigv4_models =
        builtin_models(sigv4_create, &http()).unwrap_or_else(|_| panic!("providers"));
    server.reset().await;
    let missing_sigv4 = sigv4_models.stream(&model, &context, None).result().await;
    assert!(
        missing_sigv4
            .error_message
            .as_deref()
            .is_some_and(|s| s.contains("region"))
    );
    assert!(
        server
            .received_requests()
            .await
            .is_some_and(|r| r.is_empty())
    );
    for request in [None, Some("request")] {
        server.reset().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;
        let mut options = StreamOptions::default();
        options.api_key = request.map(Into::into);
        options.env = Some(Map::from_iter([("AWS_REGION".into(), json!("us-west-2"))]));
        if request.is_some() {
            options.transform_headers = Some(Arc::new(|headers| {
                assert!(
                    headers
                        .keys()
                        .any(|key| key.eq_ignore_ascii_case("x-api-key")),
                    "transform sees the model headers"
                );
                Box::pin(async { Ok(Map::new()) })
            }));
        }
        let result = models
            .stream(&model, &context, Some(options))
            .result()
            .await;
        assert_eq!(result.stop_reason, StopReason::Error);
        let captured = server.received_requests().await.unwrap_or_default();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].url.path().ends_with("/converse-stream"));
        assert_eq!(
            captured[0].headers.contains_key("x-api-key"),
            request.is_none(),
            "transform removal by omission must survive signing"
        );
        assert!(
            captured[0].headers["authorization"]
                == format!("Bearer {}", request.unwrap_or(&marker))
        );
    }
}

/// `builtinModels` registers every built-in provider.
#[test]
fn builtin_models_registers_every_provider() {
    let models = builtin_models(CreateModelsOptions::default(), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let mut ids: Vec<String> = models
        .get_providers()
        .iter()
        .map(|provider| provider.id().to_owned())
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        [
            #[cfg(feature = "bedrock")]
            "amazon-bedrock",
            "ant-ling",
            "anthropic",
            "azure",
            "baseten",
            "cerebras",
            "cloudflare-ai-gateway",
            "cloudflare-workers-ai",
            "deepseek",
            "fireworks",
            "github-copilot",
            "google",
            "google-vertex",
            "groq",
            "huggingface",
            "kimi-coding",
            "meta",
            "minimax",
            "minimax-cn",
            "mistral",
            "moonshotai",
            "moonshotai-cn",
            "nvidia",
            "openai",
            "openai-codex",
            "opencode",
            "opencode-go",
            "openrouter",
            "qwen-token-plan",
            "qwen-token-plan-cn",
            "qwen-token-plan-individual",
            "qwen-token-plan-individual-cn",
            "together",
            "vercel-ai-gateway",
            "xai",
            "xiaomi",
            "xiaomi-token-plan-ams",
            "xiaomi-token-plan-cn",
            "xiaomi-token-plan-sgp",
            "zai",
            "zai-coding-cn"
        ]
    );
    assert!(models.get_model("openai", "gpt-5").is_some());
}

/// Vertex ADC reaches the adapter through the host-injected ambient env
/// and file capabilities: auth resolution probes `file_exists`, then the
/// token path reads the same credential file through `file_read`. The
/// malformed PEM stops the flow locally before any network exchange.
#[tokio::test]
async fn vertex_adc_uses_injected_env_and_file_capabilities() {
    let path = "/virtual/application_default_credentials.json";
    let env = MapEnv::new([
        (
            String::from("GOOGLE_CLOUD_PROJECT"),
            String::from("ambient-project"),
        ),
        (
            String::from("GOOGLE_CLOUD_LOCATION"),
            String::from("us-central1"),
        ),
        (
            String::from("GOOGLE_APPLICATION_CREDENTIALS"),
            String::from(path),
        ),
    ]);
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::new(env));
    create.file_exists = Some(Arc::new(MapFileExists::new([String::from(path)])));
    create.file_read = Some(Arc::new(MapFileRead::new([(
        String::from(path),
        br#"{"type":"service_account","client_email":"svc@example.test","private_key":"not-a-pem"}"#
            .to_vec(),
    )])));
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let model = models
        .get_model("google-vertex", "gemini-3-flash-preview")
        .unwrap_or_else(|| panic!("vertex model"));
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));

    let message = models.stream(&model, &context, None).result().await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Invalid service account private key"),
        "expected the injected credential file to reach key parsing, got: {error}"
    );
    assert!(
        !error.contains("not-a-pem"),
        "credential material leaked into the stream error: {error}"
    );
}

/// The Vertex registry probe and the ADC reader share one well-known path
/// resolution: `CLOUDSDK_CONFIG` selects the gcloud config directory on every
/// platform, so the existence check must not probe the Unix default instead.
#[tokio::test]
async fn vertex_adc_probe_uses_cloudsdk_config_path() {
    let config_dir = Path::new("/virtual/gcloud-config");
    let path = config_dir
        .join("application_default_credentials.json")
        .to_string_lossy()
        .into_owned();
    let env = MapEnv::new([
        (
            String::from("CLOUDSDK_CONFIG"),
            config_dir.to_string_lossy().into_owned(),
        ),
        (
            String::from("GOOGLE_CLOUD_PROJECT"),
            String::from("ambient-project"),
        ),
        (
            String::from("GOOGLE_CLOUD_LOCATION"),
            String::from("us-central1"),
        ),
    ]);
    let files = MapFileExists::new([path.clone()]);
    let providers = offline_providers();
    let vertex = providers
        .iter()
        .find(|provider| provider.id() == "google-vertex")
        .unwrap_or_else(|| panic!("vertex provider"));
    let resolve = &vertex
        .auth()
        .api_key
        .as_ref()
        .unwrap_or_else(|| panic!("vertex auth"))
        .resolve;
    let result = resolve(ovo_ai::auth::resolve::ApiKeyResolveInput {
        credential: None,
        env: &env,
        file_exists: &files,
        signal: &tokio_util::sync::CancellationToken::new(),
    })
    .await
    .unwrap_or_else(|error| panic!("resolve: {error}"));
    assert!(
        result.is_some(),
        "CLOUDSDK_CONFIG credentials should resolve Vertex ADC auth"
    );

    // The registry reaches the same file through the read capability: the
    // malformed PEM proves the selected credential bytes arrived at key
    // parsing, rather than a missing-file error from the Unix default path.
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::new(env));
    create.file_exists = Some(Arc::new(files));
    create.file_read = Some(Arc::new(MapFileRead::new([(
        path,
        br#"{"type":"service_account","client_email":"svc@example.test","private_key":"not-a-pem"}"#
            .to_vec(),
    )])));
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let model = models
        .get_model("google-vertex", "gemini-3-flash-preview")
        .unwrap_or_else(|| panic!("vertex model"));
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    let message = models.stream(&model, &context, None).result().await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Invalid service account private key"),
        "expected the CLOUDSDK_CONFIG credential file to reach key parsing, got: {error}"
    );
}

/// AI-API-VERTEX's single effective credential environment: a request
/// overlay selects the same ADC file for the registry probe and the adapter's
/// credential read, whether the overlay arrives on the request or in a stored
/// credential.
#[tokio::test]
async fn vertex_request_env_selects_the_adc_file() {
    let file_name = "application_default_credentials.json";
    let request_dir = Path::new("/virtual/request-gcloud");
    let registry_dir = Path::new("/virtual/registry-gcloud");
    let request_path = request_dir.join(file_name).to_string_lossy().into_owned();
    let registry_path = registry_dir.join(file_name).to_string_lossy().into_owned();
    let request_credentials = br#"{"type":"request_adc_type"}"#.to_vec();
    let registry_credentials = br#"{"type":"registry_adc_type"}"#.to_vec();
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));

    let run = async |credential: Option<ApiKeyCredential>,
                     request_env: Option<Map<String, Value>>| {
        let ambient = MapEnv::new([
            (
                String::from("CLOUDSDK_CONFIG"),
                registry_dir.to_string_lossy().into_owned(),
            ),
            (
                String::from("GOOGLE_CLOUD_PROJECT"),
                String::from("ambient-project"),
            ),
            (
                String::from("GOOGLE_CLOUD_LOCATION"),
                String::from("us-central1"),
            ),
        ]);
        let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
        if let Some(credential) = credential {
            credentials
                .modify(
                    "google-vertex",
                    Box::new(move |_| {
                        Box::pin(async move { Ok(Some(Credential::ApiKey(credential))) })
                    }),
                )
                .await
                .unwrap_or_else(|error| panic!("store credential: {error}"));
        }
        let mut create = CreateModelsOptions::default();
        create.env = Some(Arc::new(ambient));
        create.credentials = Some(credentials);
        create.file_exists = Some(Arc::new(MapFileExists::new([request_path.clone()])));
        create.file_read = Some(Arc::new(MapFileRead::new([
            (request_path.clone(), request_credentials.clone()),
            (registry_path.clone(), registry_credentials.clone()),
        ])));
        let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
        let model = models
            .get_model("google-vertex", "gemini-3-flash-preview")
            .unwrap_or_else(|| panic!("vertex model"));
        let mut options = StreamOptions::default();
        options.env = request_env;
        models
            .stream(&model, &context, Some(options))
            .result()
            .await
    };

    let mut overlay = Map::new();
    overlay.insert(
        String::from("CLOUDSDK_CONFIG"),
        Value::from(request_dir.to_string_lossy().into_owned()),
    );
    for (label, credential, request_env) in [
        ("request overlay", None, Some(overlay.clone())),
        (
            "stored credential overlay",
            Some(ApiKeyCredential {
                key: None,
                env: Some(overlay),
            }),
            None,
        ),
    ] {
        let message = run(credential, request_env).await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains("Unsupported Google credential type: request_adc_type"),
            "{label}: expected the request credential type, got: {error}"
        );
        assert!(
            !error.contains("registry_adc_type"),
            "{label}: the registry credential file was read: {error}"
        );
    }
}

async fn replay_cloudflare_route(entry: &Value) {
    let name = entry["name"].as_str().unwrap_or_default();
    let provider_id = entry["provider"].as_str().unwrap_or_default();
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    if let Some(stored) = credential(&entry["credential"]) {
        credentials
            .modify(
                provider_id,
                Box::new(move |_| Box::pin(async move { Ok(Some(Credential::ApiKey(stored))) })),
            )
            .await
            .unwrap_or_else(|error| panic!("{name}: store credential: {error}"));
    }
    let env_pairs = entry["env"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, value)| (key.clone(), value.as_str().unwrap_or_default().to_owned()));
    let ambient: Arc<dyn Env> = Arc::new(MapEnv::new(env_pairs));
    let mut create = CreateModelsOptions::default();
    create.credentials = Some(credentials);
    create.env = Some(ambient);
    create.file_read = Some(no_files());
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("{name}: models: {e}"));
    let model_id = entry["modelId"].as_str().unwrap_or_default();
    let mut model = models
        .get_models(Some(provider_id))
        .into_iter()
        .find(|model| model.id == model_id)
        .unwrap_or_else(|| panic!("{name}: model {model_id}"));
    let server = serve_sse().await;
    model.base_url = local_model_base_url(&server, &model.base_url, provider_id);
    let context: Context = serde_json::from_value(entry["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    let mut options = StreamOptions::default();
    options.max_retries = Some(0);
    if let Some(headers) = entry["options"]["headers"].as_object() {
        options.headers = Some(headers.clone());
    }
    if let Some(api_key) = entry["options"]["apiKey"].as_str() {
        options.api_key = Some(secrecy::SecretString::from(String::from(api_key)));
    }
    if let Some(env) = entry["options"]["env"].as_object() {
        options.env = Some(env.clone());
    }
    let repetitions = entry["repeat"].as_u64().unwrap_or(1);
    for _ in 0..repetitions {
        if entry["streamMethod"].as_str() == Some("streamSimple") {
            let mut simple = SimpleStreamOptions::default();
            simple.base = options.clone();
            let _ = models
                .stream_simple(&model, &context, Some(simple))
                .result()
                .await;
        } else {
            let _ = models
                .stream(&model, &context, Some(options.clone()))
                .result()
                .await;
        }
    }
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests.len(),
        usize::try_from(repetitions).unwrap_or_else(|_| panic!("{name}: repeat fits usize")),
        "{name}: request count"
    );
    let expected_headers = entry["requestHeaders"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: requestHeaders"));
    for request in &requests {
        assert_eq!(
            request.method.as_str(),
            entry["method"].as_str().unwrap_or_default(),
            "{name}: method"
        );
        let path = request.url.query().map_or_else(
            || request.url.path().to_owned(),
            |query| format!("{}?{query}", request.url.path()),
        );
        assert_eq!(
            path,
            entry["path"].as_str().unwrap_or_default(),
            "{name}: path"
        );
        assert_eq!(
            recorded_request_headers(request),
            expected_headers.clone(),
            "{name}: headers"
        );
    }
}

fn single_user_context() -> Context {
    serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"))
}

fn no_retry_options() -> StreamOptions {
    let mut options = StreamOptions::default();
    options.max_retries = Some(0);
    options
}

fn cloudflare_models_with_ambient_all(
    credentials: Option<Arc<dyn CredentialStore>>,
) -> Arc<Models> {
    let ambient: Arc<dyn Env> = Arc::new(MapEnv::new([
        (
            String::from("CLOUDFLARE_API_KEY"),
            String::from("ambient-token"),
        ),
        (
            String::from("CLOUDFLARE_ACCOUNT_ID"),
            String::from("ambient-account"),
        ),
        (
            String::from("CLOUDFLARE_GATEWAY_ID"),
            String::from("ambient-gateway"),
        ),
    ]));
    let mut create = CreateModelsOptions::default();
    create.credentials = credentials;
    create.env = Some(ambient);
    create.file_read = Some(no_files());
    builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"))
}

fn rebased_cloudflare_model(
    models: &Models,
    server: &MockServer,
    provider_id: &str,
    api: &str,
) -> Model {
    let mut model = models
        .get_models(Some(provider_id))
        .into_iter()
        .find(|model| model.api.as_str() == api)
        .unwrap_or_else(|| panic!("{provider_id}/{api} model"));
    model.base_url = local_model_base_url(server, &model.base_url, provider_id);
    model
}

async fn assert_no_requests(server: &MockServer, label: &str) {
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("recorded requests unavailable"))
            .is_empty(),
        "{label}"
    );
}

async fn cloudflare_missing_ids_make_no_http() {
    let ambient: Arc<dyn Env> = Arc::new(MapEnv::new([(
        String::from("CLOUDFLARE_API_KEY"),
        String::from("ambient-token"),
    )]));
    let mut create = CreateModelsOptions::default();
    create.env = Some(ambient);
    create.file_read = Some(no_files());
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(
        &models,
        &server,
        "cloudflare-ai-gateway",
        "anthropic-messages",
    );
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    assert_eq!(message.stop_reason, StopReason::Error, "missing ids stop");
    assert_eq!(
        message.error_message.as_deref(),
        Some("Provider is not configured: cloudflare-ai-gateway"),
        "missing ids error"
    );
    assert_no_requests(&server, "missing account/gateway ids produce no HTTP").await;
}

async fn cloudflare_empty_stored_key_makes_no_http() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    credentials
        .modify(
            "cloudflare-ai-gateway",
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(String::new())),
                        env: json!({
                            "CLOUDFLARE_ACCOUNT_ID": "stored-account",
                            "CLOUDFLARE_GATEWAY_ID": "stored-gateway"
                        })
                        .as_object()
                        .cloned(),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("store empty key: {error}"));
    let models = cloudflare_models_with_ambient_all(Some(credentials));
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(
        &models,
        &server,
        "cloudflare-ai-gateway",
        "anthropic-messages",
    );
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("Provider is not configured: cloudflare-ai-gateway"),
        "empty stored key error"
    );
    assert_no_requests(
        &server,
        "empty stored key fell back to ambient auth and produced HTTP",
    )
    .await;
}

async fn cloudflare_denied_store_makes_no_http() {
    let models = cloudflare_models_with_ambient_all(Some(Arc::new(DenyStore)));
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(
        &models,
        &server,
        "cloudflare-ai-gateway",
        "anthropic-messages",
    );
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Credential store read failed for cloudflare-ai-gateway"),
        "denied store surfaces the store wrap: {error}"
    );
    assert_no_requests(
        &server,
        "denied store fell back to ambient auth and produced HTTP",
    )
    .await;
}

async fn cloudflare_invalid_endpoint_env_makes_no_http() {
    let models = cloudflare_models_with_ambient_all(None);
    let server = serve_sse().await;
    let context = single_user_context();
    for (provider_id, name, value, method) in [
        (
            "cloudflare-ai-gateway",
            "CLOUDFLARE_ACCOUNT_ID",
            json!(""),
            CloudflareTestMethod::Stream,
        ),
        (
            "cloudflare-ai-gateway",
            "CLOUDFLARE_GATEWAY_ID",
            json!(""),
            CloudflareTestMethod::StreamSimple,
        ),
        (
            "cloudflare-ai-gateway",
            "CLOUDFLARE_ACCOUNT_ID",
            json!(true),
            CloudflareTestMethod::Stream,
        ),
        (
            "cloudflare-workers-ai",
            "CLOUDFLARE_ACCOUNT_ID",
            json!(""),
            CloudflareTestMethod::StreamSimple,
        ),
    ] {
        let model = rebased_cloudflare_model(&models, &server, provider_id, "openai-completions");
        let mut options = no_retry_options();
        options.env = Some(
            json!({ name: value })
                .as_object()
                .cloned()
                .unwrap_or_else(|| panic!("env object")),
        );
        let message = match method {
            CloudflareTestMethod::Stream => {
                models
                    .stream(&model, &context, Some(options))
                    .result()
                    .await
            }
            CloudflareTestMethod::StreamSimple => {
                let mut simple = SimpleStreamOptions::default();
                simple.base = options;
                models
                    .stream_simple(&model, &context, Some(simple))
                    .result()
                    .await
            }
        };
        assert_eq!(
            message.stop_reason,
            StopReason::Error,
            "{provider_id}/{name}/{}: stop",
            method.label()
        );
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains(&format!("Invalid Cloudflare {name}")),
            "{provider_id}/{name}/{}: error: {error}",
            method.label()
        );
    }
    assert_no_requests(&server, "invalid endpoint env produced HTTP").await;
}

async fn malformed_stored_id_gives_no_auth(
    provider: &SpecProvider,
    provider_id: &str,
    invalid_name: &str,
    malformed: Value,
) {
    let mut stored_env = json!({
        "CLOUDFLARE_ACCOUNT_ID": "stored-account",
        "CLOUDFLARE_GATEWAY_ID": "stored-gateway"
    })
    .as_object()
    .cloned()
    .unwrap_or_else(|| panic!("stored env object"));
    stored_env.insert(String::from(invalid_name), malformed.clone());
    let credential = ApiKeyCredential {
        key: Some(secrecy::SecretString::from(String::from("stored-token"))),
        env: Some(stored_env),
    };
    let resolve = &provider
        .auth()
        .api_key
        .as_ref()
        .unwrap_or_else(|| panic!("{provider_id} auth"))
        .resolve;
    let ambient = Arc::new(MapEnv::new([
        (
            String::from("CLOUDFLARE_API_KEY"),
            String::from("ambient-token"),
        ),
        (
            String::from("CLOUDFLARE_ACCOUNT_ID"),
            String::from("ambient-account"),
        ),
        (
            String::from("CLOUDFLARE_GATEWAY_ID"),
            String::from("ambient-gateway"),
        ),
    ]));
    let files = MapFileExists::new([]);
    let resolved = resolve(ovo_ai::auth::resolve::ApiKeyResolveInput {
        credential: Some(&credential),
        env: ambient.as_ref(),
        file_exists: &files,
        signal: &tokio_util::sync::CancellationToken::new(),
    })
    .await
    .unwrap_or_else(|error| panic!("{provider_id}/{invalid_name}: resolve: {error}"));
    assert!(
        resolved.is_none(),
        "{provider_id}/{invalid_name}={malformed}: malformed stored ID resolved auth"
    );

    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let stored = credential.clone();
    credentials
        .modify(
            provider_id,
            Box::new(move |_| Box::pin(async move { Ok(Some(Credential::ApiKey(stored))) })),
        )
        .await
        .unwrap_or_else(|error| panic!("{provider_id}: store credential: {error}"));
    let models = cloudflare_models_with_ambient_all(Some(credentials));
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(&models, &server, provider_id, "openai-completions");
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    assert_eq!(
        message.error_message.as_deref(),
        Some(format!("Provider is not configured: {provider_id}").as_str()),
        "{provider_id}/{invalid_name}={malformed}: stream error"
    );
    assert_no_requests(
        &server,
        &format!("{provider_id}/{invalid_name}={malformed}: malformed stored ID produced HTTP"),
    )
    .await;
}

async fn cloudflare_malformed_stored_ids_give_no_auth() {
    let providers = offline_providers();
    for (provider_id, invalid_name) in [
        ("cloudflare-ai-gateway", "CLOUDFLARE_ACCOUNT_ID"),
        ("cloudflare-ai-gateway", "CLOUDFLARE_GATEWAY_ID"),
        ("cloudflare-workers-ai", "CLOUDFLARE_ACCOUNT_ID"),
    ] {
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{provider_id} provider"));
        for malformed in [json!(""), json!(true), json!(1), Value::Null] {
            malformed_stored_id_gives_no_auth(provider, provider_id, invalid_name, malformed).await;
        }
    }
}

async fn cloudflare_workers_ignores_malformed_stored_gateway_id() {
    let provider_id = "cloudflare-workers-ai";
    let credential = ApiKeyCredential {
        key: Some(secrecy::SecretString::from(String::from("stored-token"))),
        env: json!({
            "CLOUDFLARE_ACCOUNT_ID": "stored-account",
            "CLOUDFLARE_GATEWAY_ID": null
        })
        .as_object()
        .cloned(),
    };
    let providers = offline_providers();
    let provider = providers
        .iter()
        .find(|provider| provider.id() == provider_id)
        .unwrap_or_else(|| panic!("{provider_id} provider"));
    let resolve = &provider
        .auth()
        .api_key
        .as_ref()
        .unwrap_or_else(|| panic!("{provider_id} auth"))
        .resolve;
    let ambient = MapEnv::new([
        (
            String::from("CLOUDFLARE_API_KEY"),
            String::from("ambient-token"),
        ),
        (
            String::from("CLOUDFLARE_ACCOUNT_ID"),
            String::from("ambient-account"),
        ),
        (
            String::from("CLOUDFLARE_GATEWAY_ID"),
            String::from("ambient-gateway"),
        ),
    ]);
    let files = MapFileExists::new([]);
    let resolved = resolve(ovo_ai::auth::resolve::ApiKeyResolveInput {
        credential: Some(&credential),
        env: &ambient,
        file_exists: &files,
        signal: &tokio_util::sync::CancellationToken::new(),
    })
    .await
    .unwrap_or_else(|error| panic!("{provider_id}: resolve: {error}"));
    assert!(
        resolved.is_some(),
        "{provider_id}: a malformed ignored gateway ID removed auth"
    );

    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let stored = credential.clone();
    credentials
        .modify(
            provider_id,
            Box::new(move |_| Box::pin(async move { Ok(Some(Credential::ApiKey(stored))) })),
        )
        .await
        .unwrap_or_else(|error| panic!("{provider_id}: store credential: {error}"));
    let models = cloudflare_models_with_ambient_all(Some(credentials));
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(&models, &server, provider_id, "openai-completions");
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    assert_ne!(
        message.stop_reason,
        StopReason::Error,
        "{provider_id}: ignored gateway ID stopped the stream"
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 1, "{provider_id}: request count");
    assert_eq!(
        requests[0].url.path(),
        "/client/v4/accounts/stored-account/ai/v1/chat/completions",
        "{provider_id}: account path"
    );
}

async fn cloudflare_direct_call_keeps_placeholders(entry: &Value) {
    let provider = ovo_ai::providers::cloudflare_ai_gateway(&http())
        .unwrap_or_else(|e| panic!("cloudflare provider: {e}"));
    let provider_models = provider.get_models();
    let model_id = entry["modelId"].as_str().unwrap_or_default();
    let catalog_model = provider_models
        .iter()
        .find(|model| model.id == model_id)
        .unwrap_or_else(|| panic!("cloudflare direct model {model_id}"));
    let server = serve_sse().await;
    let mut model = catalog_model.clone();
    model.base_url = local_model_base_url(&server, &model.base_url, "cloudflare-ai-gateway");
    let context: Context = serde_json::from_value(entry["context"].clone())
        .unwrap_or_else(|e| panic!("direct context: {e}"));
    let mut options = StreamOptions::default();
    let api_key = entry["apiKey"]
        .as_str()
        .unwrap_or_else(|| panic!("direct apiKey"));
    options.api_key = Some(secrecy::SecretString::from(String::from(api_key)));
    options.max_retries = Some(0);
    let _ = provider
        .stream(&model, normalize_context(&context), options)
        .result()
        .await;
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 1, "direct unresolved request count");
    let request = &requests[0];
    assert_eq!(
        request.method.as_str(),
        entry["method"].as_str().unwrap_or_default(),
        "direct unresolved method"
    );
    let path = request.url.query().map_or_else(
        || request.url.path().to_owned(),
        |query| format!("{}?{query}", request.url.path()),
    );
    assert_eq!(
        path,
        entry["path"].as_str().unwrap_or_default(),
        "direct unresolved placeholders"
    );
    let expected_headers = entry["requestHeaders"]
        .as_object()
        .unwrap_or_else(|| panic!("direct unresolved requestHeaders"));
    assert_eq!(
        recorded_request_headers(request),
        expected_headers.clone(),
        "direct unresolved headers"
    );
}

/// Auth resolution runs again for each request, and endpoint expansion never
/// writes back into the catalog template a later request starts from.
async fn cloudflare_reresolves_credentials_without_touching_template() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let mut create = CreateModelsOptions::default();
    create.credentials = Some(Arc::clone(&credentials));
    create.env = Some(empty_env());
    create.file_read = Some(no_files());
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let server = serve_sse().await;
    let context: Context = serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"));
    for (account, gateway) in [
        ("first-account", "first-gateway"),
        ("second-account", "second-gateway"),
    ] {
        credentials
            .modify(
                "cloudflare-ai-gateway",
                Box::new(move |_| {
                    Box::pin(async move {
                        Ok(Some(Credential::ApiKey(ApiKeyCredential {
                            key: Some(secrecy::SecretString::from(String::from("stored-token"))),
                            env: json!({
                                "CLOUDFLARE_ACCOUNT_ID": account,
                                "CLOUDFLARE_GATEWAY_ID": gateway
                            })
                            .as_object()
                            .cloned(),
                        })))
                    })
                }),
            )
            .await
            .unwrap_or_else(|error| panic!("store {account}: {error}"));
        let mut model = models
            .get_models(Some("cloudflare-ai-gateway"))
            .into_iter()
            .find(|model| model.api.as_str() == "openai-completions")
            .unwrap_or_else(|| panic!("cloudflare completions model"));
        model.base_url = local_model_base_url(&server, &model.base_url, "cloudflare-ai-gateway");
        let mut options = StreamOptions::default();
        options.max_retries = Some(0);
        let _ = models
            .stream(&model, &context, Some(options))
            .result()
            .await;
    }
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2, "re-resolution request count");
    assert_eq!(
        requests[0].url.path(),
        "/v1/first-account/first-gateway/compat/chat/completions",
        "first credential path"
    );
    assert_eq!(
        requests[1].url.path(),
        "/v1/second-account/second-gateway/compat/chat/completions",
        "second credential path"
    );
}

async fn cloudflare_workers_resolution_ignores_gateway_id() {
    let case = vectors()
        .into_iter()
        .find(|entry| entry["id"].as_str() == Some("cloudflare-workers-ai"))
        .unwrap_or_else(|| panic!("cloudflare-workers-ai vector"));
    let resolution = case["resolutions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|entry| entry["name"].as_str() == Some("ambient-key-stored-ids"))
        .unwrap_or_else(|| panic!("workers ambient-key-stored-ids resolution"));
    let (env, files) = resolution_env_and_files(resolution);
    let stored = credential(&resolution["credential"]);
    let providers = offline_providers();
    let provider = providers
        .iter()
        .find(|provider| provider.id() == "cloudflare-workers-ai")
        .unwrap_or_else(|| panic!("cloudflare-workers-ai provider"));
    let resolve = &provider
        .auth()
        .api_key
        .as_ref()
        .unwrap_or_else(|| panic!("workers auth"))
        .resolve;
    let result = resolve(ovo_ai::auth::resolve::ApiKeyResolveInput {
        credential: stored.as_ref(),
        env: &env,
        file_exists: &files,
        signal: &tokio_util::sync::CancellationToken::new(),
    })
    .await
    .unwrap_or_else(|error| panic!("workers resolve: {error}"));
    let got = recorded_auth(result.as_ref());
    assert!(
        js_value_eq(&got, &resolution["result"]),
        "workers resolution drops the gateway id\n  got:  {got}\n  want: {}",
        resolution["result"]
    );
}

async fn cloudflare_invalid_auth_headers_make_no_http() {
    let models = cloudflare_models_with_ambient_all(None);
    let server = serve_sse().await;
    let model = rebased_cloudflare_model(
        &models,
        &server,
        "cloudflare-ai-gateway",
        "openai-completions",
    );
    let mut options = no_retry_options();
    options.headers = json!({ "cf-aig-authorization": "Bearer bad\nvalue" })
        .as_object()
        .cloned();
    let message = models
        .stream(&model, &single_user_context(), Some(options))
        .result()
        .await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "invalid auth header stop"
    );
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("invalid request header value"),
        "invalid auth header error: {error}"
    );
    assert_no_requests(&server, "invalid auth header produced HTTP").await;
}

async fn cloudflare_gateway_bearer_does_not_follow_redirects() {
    let models = cloudflare_models_with_ambient_all(None);
    let redirector = MockServer::start().await;
    let target = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(307)
                .insert_header("location", format!("{}/forwarded", target.uri())),
        )
        .mount(&redirector)
        .await;
    let model = rebased_cloudflare_model(
        &models,
        &redirector,
        "cloudflare-ai-gateway",
        "anthropic-messages",
    );
    let message = models
        .stream(&model, &single_user_context(), Some(no_retry_options()))
        .result()
        .await;
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "redirect stays an in-band error"
    );
    assert_eq!(
        redirector
            .received_requests()
            .await
            .unwrap_or_default()
            .len(),
        1,
        "redirector request count"
    );
    assert_no_requests(&target, "cross-origin redirect received the Gateway bearer").await;
}

#[derive(Clone, Copy)]
enum CloudflareTestMethod {
    Stream,
    StreamSimple,
}

impl CloudflareTestMethod {
    const fn label(self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::StreamSimple => "streamSimple",
        }
    }
}

/// Cancellation reaches the adapter inside the Cloudflare wrapper unchanged:
/// a token cancelled before either request method starts produces no HTTP.
async fn cloudflare_cancellation_reaches_adapter() {
    let provider = ovo_ai::providers::cloudflare_ai_gateway(&http())
        .unwrap_or_else(|e| panic!("cloudflare provider: {e}"));
    let provider_models = provider.get_models();
    let catalog_model = provider_models
        .iter()
        .find(|model| model.api.as_str() == "openai-completions")
        .unwrap_or_else(|| panic!("cloudflare completions model"));
    let context = normalize_context(&single_user_context());
    for method in [
        CloudflareTestMethod::Stream,
        CloudflareTestMethod::StreamSimple,
    ] {
        let server = serve_sse().await;
        let mut model = catalog_model.clone();
        model.base_url = local_model_base_url(&server, &model.base_url, "cloudflare-ai-gateway");
        let mut options = no_retry_options();
        options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
        let signal = tokio_util::sync::CancellationToken::new();
        signal.cancel();
        options.signal = Some(signal);
        let stream = match method {
            CloudflareTestMethod::Stream => provider.stream(&model, context.clone(), options),
            CloudflareTestMethod::StreamSimple => {
                let mut simple = SimpleStreamOptions::default();
                simple.base = options;
                provider.stream_simple(&model, context.clone(), simple)
            }
        };
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            StopReason::Aborted,
            "{}: cancellation stop",
            method.label()
        );
        assert_no_requests(
            &server,
            &format!("{}: cancellation before send produced HTTP", method.label()),
        )
        .await;
    }
}

/// parity: AI-API-CLOUDFLARE
#[tokio::test]
async fn cloudflare_routes() {
    let case = vectors()
        .into_iter()
        .find(|entry| entry["id"].as_str() == Some("cloudflare-ai-gateway"))
        .unwrap_or_else(|| panic!("cloudflare-ai-gateway vector"));
    let cases = case["cloudflareRoutes"]["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("cloudflareRoutes cases"));
    for entry in cases {
        replay_cloudflare_route(entry).await;
    }
    cloudflare_missing_ids_make_no_http().await;
    cloudflare_empty_stored_key_makes_no_http().await;
    cloudflare_denied_store_makes_no_http().await;
    cloudflare_invalid_endpoint_env_makes_no_http().await;
    cloudflare_malformed_stored_ids_give_no_auth().await;
    cloudflare_workers_ignores_malformed_stored_gateway_id().await;
    cloudflare_reresolves_credentials_without_touching_template().await;
    cloudflare_direct_call_keeps_placeholders(&case["cloudflareRoutes"]["directUnresolved"]).await;
    cloudflare_gateway_bearer_does_not_follow_redirects().await;
    cloudflare_invalid_auth_headers_make_no_http().await;
    cloudflare_workers_resolution_ignores_gateway_id().await;
    cloudflare_cancellation_reaches_adapter().await;
}

async fn copilot_auth_inputs_make_no_http(provider: &SpecProvider) {
    let provider_models = provider.get_models();
    let catalog_model = provider_models
        .iter()
        .find(|model| model.api.as_str() == "anthropic-messages")
        .unwrap_or_else(|| panic!("github-copilot anthropic model"));
    let context = single_user_context();

    let empty_server = serve_sse().await;
    let mut empty_model = catalog_model.clone();
    empty_model.base_url =
        local_model_base_url(&empty_server, &empty_model.base_url, "github-copilot");
    let mut empty_options = no_retry_options();
    empty_options.api_key = Some(secrecy::SecretString::from(String::new()));
    let empty_message = provider
        .stream(&empty_model, normalize_context(&context), empty_options)
        .result()
        .await;
    assert_eq!(
        empty_message.error_message.as_deref(),
        Some("No API key for provider: github-copilot"),
        "empty Copilot token error"
    );
    assert_no_requests(&empty_server, "empty Copilot token produced HTTP").await;

    let invalid_server = serve_sse().await;
    let mut invalid_model = catalog_model.clone();
    invalid_model.base_url =
        local_model_base_url(&invalid_server, &invalid_model.base_url, "github-copilot");
    let mut invalid_options = no_retry_options();
    invalid_options.api_key = Some(secrecy::SecretString::from(String::from("sk-test")));
    invalid_options.headers = json!({ "authorization": "Bearer bad\nvalue" })
        .as_object()
        .cloned();
    let invalid_message = provider
        .stream(&invalid_model, normalize_context(&context), invalid_options)
        .result()
        .await;
    assert_eq!(
        invalid_message.stop_reason,
        StopReason::Error,
        "invalid Copilot auth header stop"
    );
    let error = invalid_message.error_message.unwrap_or_default();
    assert!(
        error.contains("invalid request header value"),
        "invalid Copilot auth header error: {error}"
    );
    assert_no_requests(&invalid_server, "invalid Copilot auth header produced HTTP").await;
}

/// parity: AI-API-COPILOT-HEADERS
#[tokio::test]
async fn copilot_headers() {
    let case = vectors()
        .into_iter()
        .find(|entry| entry["id"].as_str() == Some("github-copilot"))
        .unwrap_or_else(|| panic!("github-copilot vector"));
    let cases = case["copilotHeaders"]["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("github-copilot copilotHeaders cases"));
    let env = empty_env();
    let files = no_files();
    let providers = builtin_providers(&http(), &env, &files, &ovo_ai::auth::system_clock())
        .unwrap_or_else(|e| panic!("builtin providers: {e}"));
    for entry in cases {
        let name = entry["name"].as_str().unwrap_or_default();
        let provider_id = entry["provider"].as_str().unwrap_or_default();
        let provider = providers
            .iter()
            .find(|provider| provider.id() == provider_id)
            .unwrap_or_else(|| panic!("{name}: provider {provider_id}"));
        let model_id = entry["modelId"].as_str().unwrap_or_default();
        let models = provider.get_models();
        let catalog_model = models
            .iter()
            .find(|model| model.id == model_id)
            .unwrap_or_else(|| panic!("{name}: model {model_id}"));
        let server = serve_sse().await;
        let mut model = catalog_model.clone();
        model.base_url = local_model_base_url(&server, &model.base_url, provider_id);
        let context: Context = serde_json::from_value(entry["context"].clone())
            .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let mut options = StreamOptions::default();
        let api_key = entry["apiKey"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: apiKey"));
        options.api_key = Some(secrecy::SecretString::from(String::from(api_key)));
        options.max_retries = Some(0);
        let _ = provider
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(requests.len(), 1, "{name}: request count");
        let request = &requests[0];
        assert_eq!(
            request.method.as_str(),
            entry["method"].as_str().unwrap_or_default(),
            "{name}: method"
        );
        let path = request.url.query().map_or_else(
            || request.url.path().to_owned(),
            |query| format!("{}?{query}", request.url.path()),
        );
        assert_eq!(
            path,
            entry["path"].as_str().unwrap_or_default(),
            "{name}: path"
        );
        let expected_headers = entry["requestHeaders"]
            .as_object()
            .unwrap_or_else(|| panic!("{name}: requestHeaders"));
        assert_eq!(
            recorded_request_headers(request),
            expected_headers.clone(),
            "{name}: headers"
        );
        assert_eq!(
            String::from_utf8_lossy(&request.body),
            entry["requestBody"].as_str().unwrap_or_default(),
            "{name}: body"
        );
    }

    let provider = providers
        .iter()
        .find(|provider| provider.id() == "github-copilot")
        .unwrap_or_else(|| panic!("github-copilot provider"));
    copilot_auth_inputs_make_no_http(provider).await;
}

/// parity: AI-API-MISTRAL
#[tokio::test]
async fn mistral_auth_precedence() {
    let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let mut create = CreateModelsOptions::default();
    let env = MapEnv::new([("MISTRAL_API_KEY".into(), "ambient".into())]);
    assert_eq!(
        ovo_ai::auth::resolve::find_env_keys("mistral", &env),
        ["MISTRAL_API_KEY"]
    );
    create.env = Some(Arc::new(env));
    create.credentials = Some(Arc::clone(&store));
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let mut model = models
        .get_model("mistral", "codestral-latest")
        .unwrap_or_else(|| panic!("Mistral catalog model missing"));
    assert_eq!(model.base_url, "https://api.mistral.ai");
    let server = serve_sse().await;
    model.base_url = server.uri();
    let context = Context::default();
    for key in ["stored", "rotated"] {
        store
            .modify(
                "mistral",
                Box::new(move |_| {
                    Box::pin(async move {
                        Ok(Some(Credential::ApiKey(ApiKeyCredential {
                            key: Some(secrecy::SecretString::from(key)),
                            env: None,
                        })))
                    })
                }),
            )
            .await
            .unwrap_or_else(|e| panic!("credential: {e}"));
        if key == "stored" {
            let mut options = StreamOptions::default();
            // A credential substring must not change the protocol token "stop".
            options.api_key = Some(secrecy::SecretString::from("st"));
            assert_eq!(
                models
                    .complete(&model, &context, Some(options))
                    .await
                    .stop_reason,
                StopReason::Stop
            );
        }
        assert_eq!(
            models
                .stream_simple(&model, &context, None)
                .result()
                .await
                .stop_reason,
            StopReason::Stop
        );
    }
    store
        .delete("mistral")
        .await
        .unwrap_or_else(|e| panic!("delete: {e}"));
    assert_eq!(
        models.complete(&model, &context, None).await.stop_reason,
        StopReason::Stop
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 4);
    for (request, expected) in requests.iter().zip(["st", "stored", "rotated", "ambient"]) {
        assert_eq!(request.url.path(), "/v1/chat/completions");
        assert!(request.headers["authorization"] == format!("Bearer {expected}"));
    }
}
