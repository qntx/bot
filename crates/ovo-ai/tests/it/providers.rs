//! `AI-PROVIDERS-CORE`: the built-in providers against pi's
//! `builtinProviders()`.

use std::{path::Path, sync::Arc};

use futures::StreamExt;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::auth::file_exists::MapFileExists;
use ovo_ai::auth::file_read::{FileRead, MapFileRead, NoFileRead};
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{ApiKeyCredential, AuthResult, Credential};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::CreateModelsOptions;
use ovo_ai::options::StreamOptions;
use ovo_ai::provider::{ModelType, Provider, model_ids};
use ovo_ai::providers::{builtin_models, builtin_providers};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value, json};

const ADC_VECTOR_HOME: &str = "/home/vertex-adc";
const ADC_VECTOR_DEFAULT: &str =
    "/home/vertex-adc/.config/gcloud/application_default_credentials.json";
const ADC_FILE_NAME: &str = "application_default_credentials.json";

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/providers.json")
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
fn recorded(result: Option<&AuthResult>) -> Value {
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

/// parity: AI-PROVIDERS-CORE
#[tokio::test]
async fn builtin_providers_match_upstream() {
    let providers = builtin_providers(&http(), &empty_env(), &no_files())
        .unwrap_or_else(|e| panic!("providers: {e}"));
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
            provider.headers().is_some(),
            !case["headers"].is_null(),
            "{id}: headers"
        );
        let auth = provider.auth();
        let api_key = auth
            .api_key
            .as_ref()
            .unwrap_or_else(|| panic!("{id}: no API key auth"));
        assert_eq!(api_key.name, case["apiKeyAuth"], "{id}: API key auth name");
        // OAuth sign-in arrives with the OAuth flows (M5).
        assert!(auth.oauth.is_none(), "{id}: oauth");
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
            let got = recorded(result.as_ref().ok().and_then(Option::as_ref));
            assert!(
                js_value_eq(&got, &resolution["result"]),
                "{id}/{name}\n  got:  {got}\n  want: {}",
                resolution["result"]
            );
        }
        let models = provider.get_models();
        let catalog = ovo_ai::catalog::models(id, ModelType::Chat)
            .unwrap_or_else(|e| panic!("{id}: catalog: {e}"));
        let catalog_ids: Vec<&str> = catalog.iter().map(|model| model_ids(model).1).collect();
        let model_ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(model_ids, catalog_ids, "{id}: chat models");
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
    for provider in builtin_providers(&http(), &empty_env(), &no_files())
        .unwrap_or_else(|e| panic!("providers: {e}"))
    {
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
            let expected = if id == "google-vertex" {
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
            "anthropic" => &["anthropic-messages"],
            "google" => &["google-generative-ai"],
            "google-vertex" => &["google-vertex"],
            "openai" | "xai" => &["openai-responses"],
            "openrouter" => &["openai-completions", "anthropic-messages"],
            "azure" => &["azure-openai-responses", "openai-completions"],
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
            ovo_ai::types::content::StopReason::Error,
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
            "anthropic",
            "azure",
            "deepseek",
            "google",
            "google-vertex",
            "groq",
            "openai",
            "openrouter",
            "xai"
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
    let providers = builtin_providers(&http(), &empty_env(), &no_files())
        .unwrap_or_else(|e| panic!("providers: {e}"));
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
                        Box::pin(async move { Some(Credential::ApiKey(credential)) })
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
