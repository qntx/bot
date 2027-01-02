// Ported from earendil-works/pi packages/ai/test/azure-models.test.ts (MIT).
//! `AI-PROVIDERS-ALL`: the built-in providers against pi's
//! `builtinProviders()`.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::auth::file_exists::MapFileExists;
#[cfg(feature = "host")]
use ovo_ai::auth::file_exists::ProcessFileExists;
use ovo_ai::auth::file_read::{FileRead, MapFileRead, NoFileRead};
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{ApiKeyCredential, AuthResult, Credential};
use ovo_ai::auth::types::{AuthError, CredentialInfo, OAuthCredential};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::{CreateModelsOptions, Models};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::{ModelType, Provider, model_ids};
use ovo_ai::providers::{builtin_models, builtin_providers};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::api::Api;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector, vector_cases};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path};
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

fn offline_providers() -> Vec<Arc<dyn Provider>> {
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
    let ids: Vec<&str> = providers.iter().map(|provider| provider.id()).collect();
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
    let ids: Vec<&str> = providers.iter().map(|provider| provider.id()).collect();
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
                signal: &CancellationToken::new(),
            })
            .await;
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

fn anthropic_federation_context() -> Context {
    serde_json::from_value(json!({
        "messages": [{ "role": "user", "content": "hi", "timestamp": 0 }]
    }))
    .unwrap_or_else(|e| panic!("context: {e}"))
}

fn anthropic_federation_model(server_uri: &str) -> Model {
    serde_json::from_value(json!({
        "id": "claude-test",
        "name": "Claude Test",
        "api": "anthropic-messages",
        "provider": "anthropic",
        "baseUrl": server_uri,
        "input": ["text"],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "reasoning": false,
        "contextWindow": 200_000,
        "maxTokens": 8192
    }))
    .unwrap_or_else(|e| panic!("model: {e}"))
}

fn anthropic_federation_options_with_env(
    assertion: &str,
    extra_env: &[(&str, &str)],
) -> CreateModelsOptions {
    let mut env = vec![
        (
            String::from("ANTHROPIC_FEDERATION_RULE_ID"),
            String::from("rule"),
        ),
        (
            String::from("ANTHROPIC_ORGANIZATION_ID"),
            String::from("org"),
        ),
        (
            String::from("ANTHROPIC_IDENTITY_TOKEN_FILE"),
            String::from("/identity.jwt"),
        ),
        (
            String::from("ANTHROPIC_SERVICE_ACCOUNT_ID"),
            String::from("sa"),
        ),
        (String::from("ANTHROPIC_WORKSPACE_ID"), String::from("ws")),
    ];
    env.extend(
        extra_env
            .iter()
            .map(|(key, value)| (String::from(*key), String::from(*value))),
    );
    let mut create = CreateModelsOptions::default();
    create.env = Some(Arc::new(MapEnv::new(env)));
    create.file_read = Some(Arc::new(MapFileRead::new([(
        String::from("/identity.jwt"),
        assertion.as_bytes().to_vec(),
    )])));
    create
}

fn anthropic_federation_options(assertion: &str) -> CreateModelsOptions {
    anthropic_federation_options_with_env(assertion, &[])
}

fn anthropic_workspace_override(workspace: &str) -> StreamOptions {
    let mut env = Map::new();
    env.insert(
        String::from("ANTHROPIC_WORKSPACE_ID"),
        Value::from(workspace),
    );
    let mut options = StreamOptions::default();
    options.env = Some(env);
    options
}

fn padded_token_response(token: &str, target_len: usize) -> String {
    let prefix = format!(r#"{{"access_token":"{token}","expires_in":3600"#);
    let spaces = target_len
        .checked_sub(prefix.len() + 1)
        .unwrap_or_else(|| panic!("token response target length"));
    format!("{}{}}}", prefix, " ".repeat(spaces))
}

/// A single identity file whose contents the test rotates between exchanges.
struct MutableFileRead(std::sync::Mutex<Vec<u8>>);

impl MutableFileRead {
    fn new(contents: &str) -> Self {
        Self(std::sync::Mutex::new(contents.as_bytes().to_vec()))
    }

    fn replace(&self, contents: &str) {
        *self
            .0
            .lock()
            .unwrap_or_else(|error| panic!("mutable identity file lock: {error}")) =
            contents.as_bytes().to_vec();
    }
}

impl std::fmt::Debug for MutableFileRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MutableFileRead").finish_non_exhaustive()
    }
}

impl FileRead for MutableFileRead {
    fn open_file(&self, _path: &str) -> std::io::Result<Box<dyn std::io::Read + '_>> {
        let bytes = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("mutable identity file lock poisoned"))?
            .clone();
        Ok(Box::new(std::io::Cursor::new(bytes)))
    }
}

const fn anthropic_sse() -> &'static str {
    concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-test\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n",
        "\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n",
        "\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n",
        "\n"
    )
}

fn token_series<S: Into<String>>(
    tokens: Vec<(S, f64)>,
) -> impl Fn(&wiremock::Request) -> ResponseTemplate + Send + Sync + 'static {
    let tokens: Vec<(String, f64)> = tokens
        .into_iter()
        .map(|(token, expires_in)| (token.into(), expires_in))
        .collect();
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    move |_request| {
        let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let Some((token, expires_in)) = tokens.get(index) else {
            return ResponseTemplate::new(500).set_body_string("unexpected token exchange");
        };
        ResponseTemplate::new(200)
            .insert_header("content-type", "application/json")
            .set_body_string(format!(
                "{{\"access_token\":\"{token}\",\"expires_in\":{expires_in}}}"
            ))
    }
}

/// Asynchronously gates token responses by exchange index. The test server
/// records the request before awaiting the gate, so tests observe that edge
/// and then choose completion order without sleeping or blocking its runtime.
#[derive(Clone)]
struct ExchangeGate {
    released: tokio::sync::watch::Sender<Vec<bool>>,
}

impl ExchangeGate {
    fn new(count: usize, open: &[usize]) -> Self {
        let mut released = vec![false; count];
        for index in open {
            released[*index] = true;
        }
        Self {
            released: tokio::sync::watch::channel(released).0,
        }
    }

    async fn wait(&self, index: usize) {
        let mut released = self.released.subscribe();
        loop {
            if released.borrow().get(index).copied().unwrap_or(false) {
                return;
            }
            if released.changed().await.is_err() {
                return;
            }
        }
    }

    fn release(&self, index: usize) {
        self.released.send_modify(|released| released[index] = true);
    }
}

/// A small HTTP/1.1 server for the order-sensitive federation scenarios.
/// Every response closes its connection, so one request maps to one observed
/// request record and reqwest opens the next request independently.
struct ControlledFederationServer {
    uri: String,
    requests: Arc<tokio::sync::Mutex<Vec<wiremock::Request>>>,
    accept: tokio::task::JoinHandle<()>,
    exchanges: tokio::sync::watch::Sender<usize>,
}

impl ControlledFederationServer {
    fn uri(&self) -> String {
        self.uri.clone()
    }

    async fn received_requests(&self) -> Option<Vec<wiremock::Request>> {
        Some(self.requests.lock().await.clone())
    }
}

impl Drop for ControlledFederationServer {
    fn drop(&mut self) {
        self.accept.abort();
    }
}

async fn serve_controlled_anthropic_federation_series<S: Into<String>>(
    tokens: Vec<(S, f64)>,
    open: &[usize],
) -> (ControlledFederationServer, ExchangeGate) {
    let tokens: Vec<(String, f64)> = tokens
        .into_iter()
        .map(|(token, expires_in)| (token.into(), expires_in))
        .collect();
    let count = tokens.len();
    let gate = ExchangeGate::new(count, open);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|error| panic!("controlled federation listen: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("controlled federation address: {error}"));
    let requests = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let accept_requests = Arc::clone(&requests);
    let accept_tokens = Arc::new(tokens);
    let accept_gate = gate.clone();
    let exchanges = tokio::sync::watch::channel(0).0;
    let token_index = exchanges.clone();
    let accept = tokio::spawn(async move {
        let mut connections = tokio::task::JoinSet::new();
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                continue;
            };
            let connection_requests = Arc::clone(&accept_requests);
            let connection_tokens = Arc::clone(&accept_tokens);
            let connection_gate = accept_gate.clone();
            let token_index = token_index.clone();
            connections.spawn(async move {
                let Some(request) = read_controlled_request(&mut socket).await else {
                    return;
                };
                connection_requests.lock().await.push(request.clone());
                let path = request.url.path().to_owned();
                let (status, content_type, body) = if path == "/v1/oauth/token" {
                    let mut index = 0;
                    token_index.send_modify(|seen| {
                        index = *seen;
                        *seen += 1;
                    });
                    if let Some((token, expires_in)) = connection_tokens.get(index) {
                        connection_gate.wait(index).await;
                        (
                            200,
                            "application/json",
                            format!("{{\"access_token\":\"{token}\",\"expires_in\":{expires_in}}}")
                                .into_bytes(),
                        )
                    } else {
                        (500, "text/plain", b"unexpected token exchange".to_vec())
                    }
                } else {
                    (
                        200,
                        "text/event-stream",
                        anthropic_sse().as_bytes().to_vec(),
                    )
                };
                write_controlled_response(&mut socket, status, content_type, &body).await;
            });
        }
    });
    let server = ControlledFederationServer {
        uri: format!("http://{address}"),
        requests,
        accept,
        exchanges,
    };
    (server, gate)
}

async fn read_controlled_request(socket: &mut tokio::net::TcpStream) -> Option<wiremock::Request> {
    use tokio::io::AsyncReadExt;

    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    let header_end = loop {
        if let Some(end) = bytes
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|position| position + 4)
        {
            break end;
        }
        if bytes.len() > 64 * 1024 {
            return None;
        }
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..read]);
    };
    let head = std::str::from_utf8(&bytes[..header_end]).ok()?;
    let mut lines = head.split("\r\n");
    let mut request_line = lines.next()?.split_whitespace();
    let method = reqwest::Method::from_bytes(request_line.next()?.as_bytes()).ok()?;
    let target = request_line.next()?.to_owned();
    let mut headers = reqwest::header::HeaderMap::new();
    let mut content_length = 0_usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':')?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            content_length = value.parse().ok()?;
        }
        headers.append(
            reqwest::header::HeaderName::from_bytes(name.as_bytes()).ok()?,
            reqwest::header::HeaderValue::from_str(value).ok()?,
        );
    }
    let mut body = bytes.split_off(header_end);
    while body.len() < content_length {
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    let url = format!("http://localhost{target}").parse().ok()?;
    Some(wiremock::Request {
        url,
        method,
        headers,
        body,
    })
}

async fn write_controlled_response(
    socket: &mut tokio::net::TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) {
    use tokio::io::AsyncWriteExt;

    let reason = if status == 200 { "OK" } else { "Error" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    if socket.write_all(head.as_bytes()).await.is_ok() {
        let _ignored = socket.write_all(body).await;
    }
}

async fn mount_anthropic_messages(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(anthropic_sse()),
        )
        .mount(server)
        .await;
}

/// Serve the federation token exchange and one successful Anthropic stream.
async fn serve_anthropic_federation() -> MockServer {
    serve_anthropic_federation_series(vec![("federated-token", 3600.0)]).await
}

async fn serve_anthropic_federation_series<S: Into<String>>(tokens: Vec<(S, f64)>) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(token_series(tokens))
        .mount(&server)
        .await;
    mount_anthropic_messages(&server).await;
    server
}

/// Wait until the server has received `count` requests; completion of the
/// condition is what synchronizes the concurrent exchange scenarios.
async fn wait_for_exchange(server: &ControlledFederationServer, count: usize) {
    let mut received = server.exchanges.subscribe();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        received.wait_for(|seen| *seen >= count),
    )
    .await
    .unwrap_or_else(|_| panic!("server received fewer than {count} exchanges"))
    .unwrap_or_else(|_| panic!("server closed"));
}

fn request_header(request: &wiremock::Request, name: &str) -> Option<String> {
    request
        .headers
        .get(name)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned())
}

fn anthropic_federation_case<'a>(vectors: &'a Value, name: &str) -> &'a Value {
    vectors["cases"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|case| case["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("federation vector {name}"))
}

fn anthropic_federation_vector_tokens(case: &Value) -> Vec<(String, f64)> {
    case["tokenResponses"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|response| {
            (
                response["access_token"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                response["expires_in"].as_f64().unwrap_or_default(),
            )
        })
        .collect()
}

fn anthropic_federation_workspace_options(workspace: &str) -> Option<StreamOptions> {
    if workspace == "ws" {
        None
    } else {
        Some(anthropic_workspace_override(workspace))
    }
}

/// Replay one frozen SDK federation sequence and report a request failure with
/// the vector case that produced it.
async fn drive_anthropic_federation_vector(models: &Arc<Models>, model: &Model, case: &Value) {
    let name = case["name"].as_str().unwrap_or_default();
    let workspaces: Vec<&str> = case["workspaces"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    match case["driver"].as_str().unwrap_or_default() {
        "sequential" | "advisory-renewal" => {
            for workspace in workspaces {
                let message = models
                    .stream(
                        model,
                        &anthropic_federation_context(),
                        anthropic_federation_workspace_options(workspace),
                    )
                    .result()
                    .await;
                assert!(
                    message.error_message.is_none(),
                    "{name} stream: {}",
                    message.error_message.unwrap_or_default()
                );
            }
        }
        "simultaneous-expiry" => {
            let first_workspace = workspaces.first().copied().unwrap_or_default();
            let first = models
                .stream(
                    model,
                    &anthropic_federation_context(),
                    anthropic_federation_workspace_options(first_workspace),
                )
                .result()
                .await;
            assert!(
                first.error_message.is_none(),
                "{name} first stream: {}",
                first.error_message.unwrap_or_default()
            );
            let second_workspace = workspaces.get(1).copied().unwrap_or_default();
            let third_workspace = workspaces.get(2).copied().unwrap_or_default();
            let second = models.stream(
                model,
                &anthropic_federation_context(),
                anthropic_federation_workspace_options(second_workspace),
            );
            let third = models.stream(
                model,
                &anthropic_federation_context(),
                anthropic_federation_workspace_options(third_workspace),
            );
            let (second, third) = futures::future::join(second.result(), third.result()).await;
            assert!(
                second.error_message.is_none(),
                "{name} stream: {}",
                second.error_message.unwrap_or_default()
            );
            assert!(
                third.error_message.is_none(),
                "{name} stream: {}",
                third.error_message.unwrap_or_default()
            );
        }
        driver => panic!("federation vector {name} needs direct replay driver {driver}"),
    }
}

/// Compare a replayed federation scenario with the SDK-frozen exchange and
/// inference sequences. The two request families are compared independently
/// because background renewal is intentionally concurrent with inference.
fn assert_anthropic_federation_vector(case: &Value, requests: &[wiremock::Request]) {
    let name = case["name"].as_str().unwrap_or_default();
    let token_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/oauth/token")
        .collect();
    let expected_exchanges = case["exchanges"].as_array().map_or(0, Vec::len);
    assert_eq!(
        token_requests.len(),
        expected_exchanges,
        "{name} token exchange count"
    );
    for (index, (request, expected)) in token_requests
        .iter()
        .zip(case["exchanges"].as_array().into_iter().flatten())
        .enumerate()
    {
        let actual_body: Value = serde_json::from_slice(&request.body)
            .unwrap_or_else(|error| panic!("{name} exchange {index} JSON: {error}"));
        let expected_body = &expected["body"];
        assert!(
            js_value_eq(&actual_body, expected_body),
            "{name} exchange {index} body"
        );
        let actual_keys: Vec<&String> = actual_body
            .as_object()
            .map_or_default(|body| body.keys().collect());
        let expected_keys: Vec<&String> = expected_body
            .as_object()
            .map_or_default(|body| body.keys().collect());
        assert_eq!(
            actual_keys, expected_keys,
            "{name} exchange {index} body key order"
        );
        for (header, value) in expected["headers"].as_object().into_iter().flatten() {
            assert_eq!(
                request_header(request, header).as_deref(),
                value.as_str(),
                "{name} exchange {index} header {header}"
            );
        }
    }

    let message_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .collect();
    let expected_messages = case["messages"].as_array().map_or(0, Vec::len);
    assert_eq!(
        message_requests.len(),
        expected_messages,
        "{name} inference request count"
    );
    for (index, (request, expected)) in message_requests
        .iter()
        .zip(case["messages"].as_array().into_iter().flatten())
        .enumerate()
    {
        for header in ["authorization", "anthropic-beta"] {
            assert_eq!(
                request_header(request, header).as_deref(),
                expected["headers"][header].as_str(),
                "{name} inference {index} header {header}"
            );
        }
        assert_eq!(
            request_header(request, "x-api-key"),
            None,
            "{name} inference {index} sends no API-key credential"
        );
        assert_eq!(
            request_header(request, "x-app"),
            None,
            "{name} inference {index} carries no Claude Code identity"
        );
    }
}

/// parity: AI-AUTH-APIKEY
/// Anthropic workload identity federation: environment resolution is last,
/// carries no request auth itself, and incomplete configuration is absent.
#[tokio::test]
async fn anthropic_federation() {
    let providers = offline_providers();
    let provider = providers
        .iter()
        .find(|provider| provider.id() == "anthropic")
        .unwrap_or_else(|| panic!("anthropic provider"));
    let resolve = &provider
        .auth()
        .api_key
        .as_ref()
        .unwrap_or_else(|| panic!("anthropic auth"))
        .resolve;
    let resolve_with = |pairs: Vec<(&str, &str)>| {
        let env = MapEnv::new(
            pairs
                .into_iter()
                .map(|(key, value)| (String::from(key), String::from(value))),
        );
        let files = MapFileExists::new([]);
        let resolve = Arc::clone(resolve);
        async move {
            (resolve)(ovo_ai::auth::resolve::ApiKeyResolveInput {
                credential: None,
                env: &env,
                file_exists: &files,
                signal: &CancellationToken::new(),
            })
            .await
        }
    };

    let federation = resolve_with(vec![
        ("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_test"),
        ("ANTHROPIC_ORGANIZATION_ID", "org-test"),
        ("ANTHROPIC_IDENTITY_TOKEN_FILE", "/identity.jwt"),
        ("ANTHROPIC_SERVICE_ACCOUNT_ID", "svac_test"),
        ("ANTHROPIC_WORKSPACE_ID", "wrkspc_test"),
    ])
    .await
    .unwrap_or_else(|error| panic!("federation resolve: {error}"))
    .unwrap_or_else(|| panic!("federation configuration resolves"));
    assert!(federation.auth.api_key.is_none(), "federation has no key");
    assert!(
        federation.auth.headers.is_none(),
        "federation has no request auth headers"
    );
    let env = federation
        .env
        .as_ref()
        .unwrap_or_else(|| panic!("federation env"));
    for (key, value) in [
        ("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_test"),
        ("ANTHROPIC_ORGANIZATION_ID", "org-test"),
        ("ANTHROPIC_IDENTITY_TOKEN_FILE", "/identity.jwt"),
        ("ANTHROPIC_SERVICE_ACCOUNT_ID", "svac_test"),
        ("ANTHROPIC_WORKSPACE_ID", "wrkspc_test"),
    ] {
        assert_eq!(
            env.get(key).and_then(Value::as_str),
            Some(value),
            "federation env {key}"
        );
    }
    assert_eq!(
        federation.source.as_deref(),
        Some("workload identity federation")
    );

    let incomplete = resolve_with(vec![
        ("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_test"),
        ("ANTHROPIC_IDENTITY_TOKEN_FILE", "/identity.jwt"),
    ])
    .await
    .unwrap_or_else(|error| panic!("incomplete resolve: {error}"));
    assert!(incomplete.is_none(), "incomplete federation is absent");

    #[cfg(feature = "host")]
    federation_identity_file_read_is_bounded_and_regular().await;
    federated_exchange_is_shared_and_wire_exact().await;
    stored_key_suppresses_federation_exchange().await;
    federation_cache_key_includes_base_url().await;
    federated_inference_error_redacts_bearer().await;
    federation_cache_vectors_match_sdk().await;
    late_old_federation_completion_does_not_replace_current().await;
    late_returned_configuration_cannot_replace_current().await;
    over_limit_assertion_sends_zero_requests().await;
    federation_input_validation_stops_before_http().await;
    malformed_federation_exchanges_stop_before_inference().await;
    federation_response_size_limit_is_exact().await;
    failed_federation_exchange_does_not_poison_cache().await;
    cancelled_federation_waiter_cannot_dispatch().await;
    surviving_federation_waiter_keeps_exchange_alive().await;
    offline_and_profile_fallback_stop_before_inference().await;
    federation_identity_is_read_fresh().await;
    federation_token_endpoint_redirect_is_not_followed().await;
    federation_inference_redirect_is_not_followed().await;
    federation_stream_error_redacts_bearer().await;
    federation_credentials_stay_out_of_partials().await;
    federation_token_is_renewed_before_delayed_dispatch().await;
    federation_token_is_renewed_after_retry_delay().await;
    federation_unauthorized_policy().await;
    federation_auth_debug_hides_env_values().await;
    federation_merged_header_precedence_and_null_suppression().await;
    federation_redacts_response_metadata_and_transformations().await;
}

/// parity: AI-AUTH-APIKEY
#[tokio::test]
async fn federation_hook_beta_defaults() {
    let server = serve_anthropic_federation().await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|_| panic!("models"));
    let mut model = anthropic_federation_model(&server.uri());
    model.headers = Some(header_map(&[("Anthropic-Beta", json!("one, two"))]));
    for (betas, expected) in [
        (json!([]), ",oauth-2025-04-20"),
        (Value::Null, "one,two,oauth-2025-04-20"),
        (json!(["oauth-2025-04-20"]), "oauth-2025-04-20"),
    ] {
        let mut options = StreamOptions::default();
        options.on_payload = Some(Arc::new(move |params, _| {
            let mut next = params.clone();
            next["betas"] = betas.clone();
            Box::pin(async move { Ok(Some(next)) })
        }));
        let reply = models
            .stream(&model, &anthropic_federation_context(), Some(options))
            .result()
            .await;
        assert_eq!(reply.stop_reason, StopReason::Stop);
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests
                .last()
                .and_then(|request| request_header(request, "anthropic-beta"))
                .as_deref(),
            Some(expected),
            "SDK appends OAuth after resolving the request override"
        );
    }
}

async fn federated_exchange_is_shared_and_wire_exact() {
    let exact_assertion = format!("{}😀", "a".repeat(16 * 1024 - 2));
    assert_eq!(
        exact_assertion.encode_utf16().count(),
        16 * 1024,
        "the exact fixture is at the UTF-16 boundary"
    );
    let file_assertion = format!(" \n{exact_assertion}\t\r");
    let (server, gate) =
        serve_controlled_anthropic_federation_series(vec![("federated-token", 3600.0)], &[]).await;
    let models = builtin_models(anthropic_federation_options(&file_assertion), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let context = anthropic_federation_context();
    let beta_options = || {
        let mut options = StreamOptions::default();
        let mut headers = Map::new();
        headers.insert(String::from("anthropic-beta"), Value::from("existing-beta"));
        headers.insert(String::from("Authorization"), Value::from(""));
        options.headers = Some(headers);
        Some(options)
    };
    let first = models.stream(&model, &context, beta_options());
    wait_for_exchange(&server, 1).await;
    let second = models.stream(&model, &context, beta_options());
    gate.release(0);
    let (first, second) = futures::future::join(first.result(), second.result()).await;
    assert!(
        first.error_message.is_none(),
        "first federated stream: {}",
        first.error_message.unwrap_or_default()
    );
    assert!(
        second.error_message.is_none(),
        "second federated stream: {}",
        second.error_message.unwrap_or_default()
    );
    let simple = models
        .stream_simple(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        simple.error_message.is_none(),
        "simple federated stream: {}",
        simple.error_message.unwrap_or_default()
    );

    let requests = server.received_requests().await.unwrap_or_default();
    let token_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/oauth/token")
        .collect();
    assert_eq!(
        token_requests.len(),
        1,
        "concurrent requests share one exchange"
    );
    let exchange_body = String::from_utf8_lossy(&token_requests[0].body).into_owned();
    let expected_body = format!(
        "{{\"grant_type\":\"urn:ietf:params:oauth:grant-type:jwt-bearer\",\"assertion\":\"{exact_assertion}\",\"federation_rule_id\":\"rule\",\"organization_id\":\"org\",\"service_account_id\":\"sa\",\"workspace_id\":\"ws\"}}"
    );
    assert!(
        exchange_body == expected_body,
        "exchange body uses the SDK field order"
    );
    assert_eq!(
        request_header(token_requests[0], "anthropic-beta").as_deref(),
        Some("oauth-2025-04-20,oidc-federation-2026-04-01"),
        "exchange beta headers"
    );

    let message_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .collect();
    assert_eq!(message_requests.len(), 3, "both inference paths sent");
    for request in message_requests {
        assert_eq!(
            request_header(request, "authorization").as_deref(),
            Some("Bearer federated-token"),
            "federated bearer"
        );
        assert_eq!(
            request_header(request, "x-api-key"),
            None,
            "federation sends no API key"
        );
    }
    let beta_values: Vec<Option<String>> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .map(|request| request_header(request, "anthropic-beta"))
        .collect();
    assert_eq!(
        beta_values
            .iter()
            .filter(|value| value.as_deref() == Some("existing-beta,oauth-2025-04-20"))
            .count(),
        2,
        "the OAuth beta appends to merged request betas: {beta_values:?}"
    );
    assert_eq!(
        beta_values
            .iter()
            .filter(|value| value.as_deref() == Some("oauth-2025-04-20"))
            .count(),
        1,
        "a request without a configured beta carries only the OAuth beta: {beta_values:?}"
    );
}

async fn stored_key_suppresses_federation_exchange() {
    let server = serve_anthropic_federation().await;
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    credentials
        .modify(
            "anthropic",
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(String::from("stored-key"))),
                        env: None,
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("store anthropic credential: {error}"));
    let mut create = anthropic_federation_options("assertion");
    create.credentials = Some(credentials);
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        message.error_message.is_none(),
        "stored-key stream: {}",
        message.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert!(
        requests
            .iter()
            .all(|request| request.url.path() != "/v1/oauth/token"),
        "a stored key suppresses the exchange"
    );
    let message_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .collect();
    assert_eq!(message_requests.len(), 1, "stored-key inference sent");
    assert_eq!(
        request_header(message_requests[0], "x-api-key").as_deref(),
        Some("stored-key"),
        "stored key authenticates inference"
    );
}

async fn federation_cache_key_includes_base_url() {
    let first_server = serve_anthropic_federation_series(vec![("first-url-token", 3600.0)]).await;
    let second_server = serve_anthropic_federation_series(vec![("second-url-token", 3600.0)]).await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let first_model = anthropic_federation_model(&first_server.uri());
    let second_model = anthropic_federation_model(&second_server.uri());
    for (model, name) in [(&first_model, "first"), (&second_model, "second")] {
        let message = models
            .stream(model, &anthropic_federation_context(), None)
            .result()
            .await;
        assert!(
            message.error_message.is_none(),
            "{name} base-url stream: {}",
            message.error_message.unwrap_or_default()
        );
    }
    for (server, token) in [
        (&first_server, "Bearer first-url-token"),
        (&second_server, "Bearer second-url-token"),
    ] {
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests
                .iter()
                .filter(|request| request.url.path() == "/v1/oauth/token")
                .count(),
            1,
            "each effective base URL performs its own exchange"
        );
        let message = requests
            .iter()
            .find(|request| request.url.path() == "/v1/messages")
            .unwrap_or_else(|| panic!("base-url inference request"));
        assert_eq!(
            request_header(message, "authorization").as_deref(),
            Some(token),
            "the base URL uses its own bearer"
        );
    }
}

async fn federated_inference_error_redacts_bearer() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_string(r#"{"access_token":"fed token% ","expires_in":3600}"#),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(400).set_body_string(
                r#"{"message":"echo Bearer fed token%|fed+token%25|fed token% "}"#,
            ),
        )
        .mount(&server)
        .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("echo"),
        "the safe part of the service error remains: {error}"
    );
    assert!(
        !error.contains("fed token%"),
        "the raw bearer is redacted: {error}"
    );
    assert!(
        !error.contains("fed+token%25"),
        "the form-encoded bearer is redacted: {error}"
    );
}

async fn advance_federation_time(seconds: u64) {
    tokio::time::pause();
    tokio::time::advance(std::time::Duration::from_secs(seconds)).await;
    tokio::time::resume();
}

async fn federation_cache_vectors_match_sdk() {
    let vectors = vector("vectors/ai/providers.json");
    let vectors = &vectors["anthropicFederation"];
    let vector_assertion = vectors["assertion"].as_str().unwrap_or_default();
    for name in [
        "cache-reuse",
        "advisory-renewal",
        "simultaneous-expiry",
        "configuration-change",
    ] {
        let case = anthropic_federation_case(vectors, name);
        if name == "advisory-renewal" {
            let (server, gate) = serve_controlled_anthropic_federation_series(
                anthropic_federation_vector_tokens(case),
                &[0],
            )
            .await;
            let models = builtin_models(anthropic_federation_options(vector_assertion), &http())
                .unwrap_or_else(|e| panic!("models: {e}"));
            let model = anthropic_federation_model(&server.uri());
            let first = models
                .stream(&model, &anthropic_federation_context(), None)
                .result()
                .await;
            assert!(
                first.error_message.is_none(),
                "advisory-renewal first stream: {}",
                first.error_message.unwrap_or_default()
            );
            advance_federation_time(80).await;
            let second = models.stream(&model, &anthropic_federation_context(), None);
            wait_for_exchange(&server, 2).await;
            let second = second.result().await;
            assert!(
                second.error_message.is_none(),
                "advisory caller can use the valid token"
            );
            // Cross the mandatory threshold while the advisory response is
            // held. The next caller must observe publication before sending.
            advance_federation_time(10).await;
            gate.release(1);
            let third = models
                .stream(&model, &anthropic_federation_context(), None)
                .result()
                .await;
            assert!(
                third.error_message.is_none(),
                "advisory-renewal third stream: {}",
                third.error_message.unwrap_or_default()
            );
            let requests = server.received_requests().await.unwrap_or_default();
            assert_anthropic_federation_vector(case, &requests);
            continue;
        }
        let server =
            serve_anthropic_federation_series(anthropic_federation_vector_tokens(case)).await;
        let models = builtin_models(anthropic_federation_options(vector_assertion), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        drive_anthropic_federation_vector(&models, &model, case).await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_anthropic_federation_vector(case, &requests);
    }
}

/// parity: AI-AUTH-APIKEY
#[tokio::test]
async fn federation_late_renewal_keeps_workspace() {
    for pending in [true, false] {
        let (server, gate) = serve_controlled_anthropic_federation_series(
            vec![("first", 1.0), ("other", 3600.0), ("renewed", 3600.0)],
            &[0, 2],
        )
        .await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|_| panic!("models"));
        let model = anthropic_federation_model(&server.uri());
        let ctx = anthropic_federation_context();
        let mut a = anthropic_workspace_override("a");
        let (entered, release) = gate_payload(&mut a);
        let delayed = models.stream(&model, &ctx, Some(a));
        tokio::time::timeout(std::time::Duration::from_secs(3), entered.notified())
            .await
            .unwrap_or_else(|_| panic!("missing initial grant"));
        let b = || models.stream(&model, &ctx, Some(anthropic_workspace_override("b")));
        let first_b = b();
        wait_for_exchange(&server, 2).await;
        let waiting = if pending {
            Some(first_b)
        } else {
            gate.release(1);
            assert_eq!(first_b.result().await.stop_reason, StopReason::Stop);
            None
        };
        advance_federation_time(2).await;
        release.notify_one();
        assert_eq!(
            delayed.result().await.stop_reason,
            StopReason::Stop,
            "A renews independently"
        );
        let second_b = b();
        if let Some(waiter) = waiting {
            gate.release(1);
            assert_eq!(waiter.result().await.stop_reason, StopReason::Stop);
        }
        let result = second_b.result().await;
        assert_eq!(
            *server.exchanges.borrow(),
            3,
            "A evicted B (pending={pending})"
        );
        assert_eq!(result.stop_reason, StopReason::Stop);
        let requests = server.received_requests().await.unwrap_or_default();
        let used = |grant: &str| {
            requests
                .iter()
                .filter(|req| request_header(req, "authorization").as_deref() == Some(grant))
                .count()
        };
        assert_eq!(used("Bearer other"), 2, "B callers must share their grant");
        assert_eq!(used("Bearer renewed"), 1, "only A uses the renewal");
    }
}

async fn late_old_federation_completion_does_not_replace_current() {
    let vectors = vector("vectors/ai/providers.json");
    let federation_vectors = &vectors["anthropicFederation"];
    let vector_assertion = federation_vectors["assertion"].as_str().unwrap_or_default();

    let case = anthropic_federation_case(federation_vectors, "late-old-configuration");
    let tokens = anthropic_federation_vector_tokens(case);
    let (server, gate) = serve_controlled_anthropic_federation_series(tokens, &[1]).await;
    let models = builtin_models(anthropic_federation_options(vector_assertion), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let old = models.stream(&model, &anthropic_federation_context(), None);
    wait_for_exchange(&server, 1).await;
    let changed = anthropic_workspace_override("changed");
    let current = models.stream(
        &model,
        &anthropic_federation_context(),
        Some(changed.clone()),
    );
    let current_message = current.result().await;
    assert!(
        current_message.error_message.is_none(),
        "current configuration stream: {}",
        current_message.error_message.unwrap_or_default()
    );
    gate.release(0);
    let old_message = old.result().await;
    assert!(
        old_message.error_message.is_none(),
        "late old-configuration stream: {}",
        old_message.error_message.unwrap_or_default()
    );
    let third = models
        .stream(
            &model,
            &anthropic_federation_context(),
            Some(changed.clone()),
        )
        .result()
        .await;
    assert!(
        third.error_message.is_none(),
        "post-late configuration stream: {}",
        third.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_anthropic_federation_vector(case, &requests);
}

async fn late_returned_configuration_cannot_replace_current() {
    let vectors = vector("vectors/ai/providers.json");
    let federation_vectors = &vectors["anthropicFederation"];
    let vector_assertion = federation_vectors["assertion"].as_str().unwrap_or_default();
    let case = anthropic_federation_case(federation_vectors, "late-returned-configuration");
    let tokens = anthropic_federation_vector_tokens(case);
    let (server, gate) = serve_controlled_anthropic_federation_series(tokens, &[1, 2]).await;
    let models = builtin_models(anthropic_federation_options(vector_assertion), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let old = models.stream(&model, &anthropic_federation_context(), None);
    wait_for_exchange(&server, 1).await;
    let changed = models
        .stream(
            &model,
            &anthropic_federation_context(),
            Some(anthropic_workspace_override("changed")),
        )
        .result()
        .await;
    assert!(
        changed.error_message.is_none(),
        "intermediate configuration stream: {}",
        changed.error_message.unwrap_or_default()
    );
    let returned = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        returned.error_message.is_none(),
        "returned configuration stream: {}",
        returned.error_message.unwrap_or_default()
    );
    gate.release(0);
    let old = old.result().await;
    assert!(
        old.error_message.is_none(),
        "late original stream: {}",
        old.error_message.unwrap_or_default()
    );
    let final_message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        final_message.error_message.is_none(),
        "final returned-configuration stream: {}",
        final_message.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_anthropic_federation_vector(case, &requests);
}

async fn over_limit_assertion_sends_zero_requests() {
    let server = serve_anthropic_federation().await;
    let over_assertion = format!("{}😀", "a".repeat(16 * 1024 - 1));
    let models = builtin_models(anthropic_federation_options(&over_assertion), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("exceeds the 16 KiB assertion limit"),
        "one UTF-16 unit over the assertion limit fails before HTTP: {error}"
    );
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "one unit over sends zero requests"
    );
}

async fn federation_input_validation_stops_before_http() {
    for (base_url, expected) in [
        (
            "http://example.com",
            "Refusing to send credential over non-https token endpoint",
        ),
        ("not a url", "Invalid token endpoint base URL"),
    ] {
        let server = MockServer::start().await;
        let mut model = anthropic_federation_model(&server.uri());
        model.base_url = String::from(base_url);
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains(expected),
            "invalid token endpoint {base_url}: {error}"
        );
    }

    {
        let server = serve_anthropic_federation().await;
        let create = anthropic_federation_options_with_env(
            "assertion",
            &[("ANTHROPIC_IDENTITY_TOKEN_FILE", "/missing.jwt")],
        );
        let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains("Failed to read the identity token file"),
            "missing identity file stops before inference: {error}"
        );
        assert!(
            !error.contains("/missing.jwt"),
            "the identity file path is redacted: {error}"
        );
        assert!(
            server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "an unreadable identity file sends no requests"
        );
    }

    {
        let server = serve_anthropic_federation().await;
        let models = builtin_models(anthropic_federation_options(""), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains("Identity token file is empty"),
            "an empty identity file stops before inference: {error}"
        );
        assert!(
            server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "an empty identity file sends no requests"
        );
    }
}

async fn malformed_federation_exchanges_stop_before_inference() {
    let malformed_cases: [(&str, u16, &str, &str, Option<&str>); 6] = [
        (
            "status",
            400,
            r#"{"error":"invalid_grant","error_description":"safe error detail","access_token":"access-secret","assertion":"assertion"}"#,
            "Token endpoint error (status 400)",
            Some("access-secret"),
        ),
        (
            "non-json",
            200,
            "not json",
            "Token endpoint returned non-JSON response (status 200)",
            None,
        ),
        (
            "missing-access",
            200,
            r#"{"access_token":"","expires_in":3600,"error":{"access_token":"nested-private","assertion":"assertion"}}"#,
            "Token endpoint response missing access_token",
            Some("nested-private"),
        ),
        (
            "unsupported-type",
            200,
            r#"{"access_token":"type-secret","token_type":"mac type-secret","expires_in":3600}"#,
            "unsupported token_type",
            Some("type-secret"),
        ),
        (
            "non-advancing",
            200,
            r#"{"access_token":"rounded-away","expires_in":1e-8}"#,
            "missing or invalid expires_in",
            Some("rounded-away"),
        ),
        (
            "expired",
            200,
            r#"{"access_token":"expired-secret","expires_in":0}"#,
            "missing or invalid expires_in",
            Some("expired-secret"),
        ),
    ];
    for (name, status, body, expected, secret) in malformed_cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/oauth/token"))
            .respond_with(
                ResponseTemplate::new(status)
                    .insert_header("content-type", "application/json")
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        let error = message.error_message.unwrap_or_default();
        assert!(
            error.contains(expected),
            "{name} exchange failure is typed: {error}"
        );
        if let Some(secret) = secret {
            assert!(
                !error.contains(secret),
                "{name} exchange failure redacts the service token: {error}"
            );
        }
        assert!(
            !error.contains("assertion"),
            "{name} exchange failure redacts the assertion: {error}"
        );
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests
                .iter()
                .filter(|request| request.url.path() == "/v1/messages")
                .count(),
            0,
            "{name} exchange failure stops before inference"
        );
        if name == "status" {
            assert!(
                !error.contains("safe error detail"),
                "status failure drops service-supplied detail: {error}"
            );
        }
    }

    long_federation_echo_is_suppressed().await;
}

async fn long_federation_echo_is_suppressed() {
    let long_assertion = "a".repeat(3000);
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(
            ResponseTemplate::new(400).set_body_string(format!("{long_assertion} trailing detail")),
        )
        .mount(&server)
        .await;
    let models = builtin_models(anthropic_federation_options(&long_assertion), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        !error.contains("aaaaaaaa"),
        "a long plain-text echo cannot expose the assertion prefix: {error}"
    );
    assert!(
        !error.contains("trailing detail"),
        "plain-text service detail is not copied into the typed failure: {error}"
    );
}

async fn federation_response_size_limit_is_exact() {
    for exact in [true, false] {
        let target_len = if exact { 1 << 20 } else { (1 << 20) + 1 };
        let body = padded_token_response("bounded-token", target_len);
        assert_eq!(body.len(), target_len, "response boundary fixture length");
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/oauth/token"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        let requests = server.received_requests().await.unwrap_or_default();
        let inference_count = requests
            .iter()
            .filter(|request| request.url.path() == "/v1/messages")
            .count();
        if exact {
            assert!(
                message.error_message.is_none(),
                "exactly 1 MiB is accepted: {}",
                message.error_message.unwrap_or_default()
            );
            assert_eq!(inference_count, 1, "exactly 1 MiB reaches inference");
        } else {
            let error = message.error_message.unwrap_or_default();
            assert!(
                error.contains("exceeded the 1048576 byte limit"),
                "one byte over 1 MiB is rejected: {error}"
            );
            assert_eq!(inference_count, 0, "one byte over stops before inference");
        }
    }
}

/// parity: AI-AUTH-APIKEY
#[tokio::test]
async fn federation_invalid_header_recovers() {
    for invalid in ["bad\nvalue", "bad\rvalue", "bad\0value"] {
        let server = MockServer::start().await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"access_token":invalid,"expires_in":3600})),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(token_series(vec![("recovered", 3600.0)]))
            .mount(&server)
            .await;
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|_| panic!("models"));
        let model = anthropic_federation_model(&server.uri());
        let call = || models.stream(&model, &anthropic_federation_context(), None);
        let failed = call().result().await;
        let recovered = call().result().await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests
                .iter()
                .map(|req| req.url.path())
                .collect::<Vec<_>>(),
            ["/v1/oauth/token", "/v1/oauth/token", "/v1/messages"],
            "invalid grant must not be cached or dispatched"
        );
        assert_eq!(failed.stop_reason, StopReason::Error);
        assert!(
            failed
                .error_message
                .as_deref()
                .is_some_and(|msg| msg.contains("invalid access_token"))
        );
        assert!(!format!("{failed:?}").contains("bad"));
        assert_eq!(recovered.stop_reason, StopReason::Stop);
    }
}

async fn failed_federation_exchange_does_not_poison_cache() {
    let server = MockServer::start().await;
    let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let respond_attempts = Arc::clone(&attempts);
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(move |_request: &wiremock::Request| {
            let index = respond_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if index == 0 {
                ResponseTemplate::new(500)
                    .insert_header("content-type", "application/json")
                    .set_body_string(r#"{"error":"server_error","error_description":"temporary"}"#)
            } else {
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_string(r#"{"access_token":"recovered-token","expires_in":3600}"#)
            }
        })
        .mount(&server)
        .await;
    mount_anthropic_messages(&server).await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let failed = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        failed
            .error_message
            .as_deref()
            .is_some_and(|error| error.contains("Token endpoint error (status 500)")),
        "the first exchange failure reaches the caller: {}",
        failed.error_message.unwrap_or_default()
    );
    let recovered = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        recovered.error_message.is_none(),
        "a failed exchange does not poison the cache: {}",
        recovered.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.url.path() == "/v1/oauth/token")
            .count(),
        2,
        "the next caller starts a fresh exchange"
    );
}

async fn cancelled_federation_waiter_cannot_dispatch() {
    let (server, gate) = serve_controlled_anthropic_federation_series(
        vec![("cancelled-token", 3600.0), ("after-cancel-token", 3600.0)],
        &[],
    )
    .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let signal = CancellationToken::new();
    let mut cancelled_options = StreamOptions::default();
    cancelled_options.signal = Some(signal.clone());
    let cancelled = models.stream(
        &model,
        &anthropic_federation_context(),
        Some(cancelled_options),
    );
    wait_for_exchange(&server, 1).await;
    signal.cancel();
    let cancelled = cancelled.result().await;
    let error = cancelled.error_message.unwrap_or_default();
    assert!(
        error.contains("aborted"),
        "cancellation stops the waiting caller: {error}"
    );

    let recovered = models.stream(&model, &anthropic_federation_context(), None);
    wait_for_exchange(&server, 2).await;
    gate.release(0);
    gate.release(1);
    let recovered = recovered.result().await;
    assert!(
        recovered.error_message.is_none(),
        "an immediate replacement starts instead of joining the retired exchange: {}",
        recovered.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    let message_requests: Vec<&wiremock::Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .collect();
    assert_eq!(
        message_requests.len(),
        1,
        "only the replacement caller dispatches inference"
    );
    assert_eq!(
        request_header(message_requests[0], "authorization").as_deref(),
        Some("Bearer after-cancel-token"),
        "the replacement exchange owns the inference credential"
    );
}

async fn surviving_federation_waiter_keeps_exchange_alive() {
    let (server, gate) =
        serve_controlled_anthropic_federation_series(vec![("surviving-token", 3600.0)], &[]).await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let signal = CancellationToken::new();
    let mut cancelled_options = StreamOptions::default();
    cancelled_options.signal = Some(signal.clone());
    let cancelled = models.stream(
        &model,
        &anthropic_federation_context(),
        Some(cancelled_options),
    );
    let surviving = models.stream(&model, &anthropic_federation_context(), None);
    wait_for_exchange(&server, 1).await;
    signal.cancel();
    let cancelled = cancelled.result().await;
    assert!(
        cancelled
            .error_message
            .unwrap_or_default()
            .contains("aborted"),
        "one waiter leaves through cancellation"
    );
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path() == "/v1/oauth/token")
            .count(),
        1,
        "the surviving waiter keeps the shared exchange"
    );
    gate.release(0);
    let surviving = surviving.result().await;
    assert!(
        surviving.error_message.is_none(),
        "the surviving waiter receives the completed exchange: {}",
        surviving.error_message.unwrap_or_default()
    );
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path() == "/v1/oauth/token")
            .count(),
        1,
        "no replacement exchange starts while a waiter survives"
    );
}

async fn offline_and_profile_fallback_stop_before_inference() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap_or_else(|error| panic!("bind offline probe port: {error}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("offline probe port: {error}"))
        .port();
    drop(listener);
    let server = MockServer::start().await;
    let mut model = anthropic_federation_model(&server.uri());
    model.base_url = format!("http://127.0.0.1:{port}");
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Failed to reach token endpoint"),
        "an offline endpoint stops before inference: {error}"
    );
    assert!(
        !error.contains("assertion"),
        "transport errors redact the assertion: {error}"
    );

    {
        let profile_server = MockServer::start().await;
        mount_anthropic_messages(&profile_server).await;
        let mut create = CreateModelsOptions::default();
        create.env = Some(Arc::new(MapEnv::new([(
            String::from("ANTHROPIC_PROFILE"),
            String::from("workload"),
        )])));
        let profile_models =
            builtin_models(create, &http()).unwrap_or_else(|e| panic!("profile_models: {e}"));
        let profile_model = anthropic_federation_model(&profile_server.uri());
        let profile_message = profile_models
            .stream(&profile_model, &anthropic_federation_context(), None)
            .result()
            .await;
        let profile_error = profile_message.error_message.unwrap_or_default();
        assert!(
            profile_error.contains("Provider is not configured: anthropic"),
            "a profile name alone is not a credential fallback: {profile_error}"
        );
        assert!(
            profile_server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "profile fallback sends no requests"
        );
    }
}

async fn federation_identity_is_read_fresh() {
    let server = serve_anthropic_federation_series(vec![
        ("restart-token-1", 29.9),
        ("restart-token-2", 130.0),
    ])
    .await;
    let files = Arc::new(MutableFileRead::new("initial-assertion"));
    let mut create = anthropic_federation_options("unused-assertion");
    create.file_read = Some(Arc::<MutableFileRead>::clone(&files));
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let first = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        first.error_message.is_none(),
        "initial identity stream: {}",
        first.error_message.unwrap_or_default()
    );
    files.replace("rotated-assertion");
    let second = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        second.error_message.is_none(),
        "rotated identity stream: {}",
        second.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    let bodies: Vec<String> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/oauth/token")
        .map(|request| String::from_utf8_lossy(&request.body).into_owned())
        .collect();
    assert_eq!(bodies.len(), 2, "expiry performs a second exchange");
    assert!(
        bodies[0].contains("initial-assertion"),
        "the first exchange reads the initial identity file"
    );
    assert!(
        bodies[1].contains("rotated-assertion"),
        "restart or rotation is read fresh at the next exchange"
    );
}

#[derive(Debug)]
struct DelayedIdentity {
    started: tokio::sync::Notify,
    release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl FileRead for DelayedIdentity {
    fn open_file(&self, _path: &str) -> std::io::Result<Box<dyn std::io::Read + '_>> {
        self.started.notify_one();
        self.release
            .lock()
            .map_err(|_| std::io::Error::other("release lock"))?
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(std::io::Error::other)?;
        Ok(Box::new(b"assertion".as_slice()))
    }
}

#[tokio::test(start_paused = true)]
async fn anthropic_federation_exchange_times_out_at_15_seconds() {
    let server = MockServer::start().await;
    let (release, wait) = std::sync::mpsc::channel();
    let file = Arc::new(DelayedIdentity {
        started: tokio::sync::Notify::new(),
        release: std::sync::Mutex::new(wait),
    });
    let mut options = anthropic_federation_options("unused");
    options.file_read = Some(Arc::<DelayedIdentity>::clone(&file));
    let models = builtin_models(options, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let start = tokio::time::Instant::now();
    let mut exchange = Box::pin(
        models
            .stream(&model, &anthropic_federation_context(), None)
            .result(),
    );
    tokio::select! {
        () = file.started.notified() => {},
        _ = &mut exchange => panic!("exchange ended before opening the file"),
    }
    tokio::time::advance(std::time::Duration::from_millis(14_999)).await;
    assert!(
        futures::poll!(&mut exchange).is_pending(),
        "deadline has not elapsed at 14999 ms"
    );
    tokio::time::advance(std::time::Duration::from_millis(1)).await;
    let message = exchange.await;
    let elapsed = start.elapsed();
    release
        .send(())
        .unwrap_or_else(|_| panic!("identity reader stopped early"));
    assert_eq!(
        elapsed,
        std::time::Duration::from_secs(15),
        "exchange deadline"
    );
    assert!(
        message
            .error_message
            .is_some_and(|s| s.contains("Token exchange timed out")),
        "delayed read must time out"
    );
    assert_no_requests(&server, "delayed file read must never reach HTTP").await;
}

async fn federation_token_endpoint_redirect_is_not_followed() {
    let first = MockServer::start().await;
    let second = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(
            ResponseTemplate::new(307)
                .insert_header("location", format!("{}/v1/oauth/token", second.uri())),
        )
        .mount(&first)
        .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&first.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("Token endpoint error (status 307)"),
        "a redirect is an exchange failure, not a follow: {error}"
    );
    assert!(
        second
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "the redirect target received no JWT bearer body"
    );
}

async fn federation_inference_redirect_is_not_followed() {
    let first = MockServer::start().await;
    let second = MockServer::start().await;
    Mock::given(path("/v1/oauth/token"))
        .respond_with(token_series(vec![("redirect-token", 3600.0)]))
        .mount(&first)
        .await;
    Mock::given(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(307)
                .insert_header("location", format!("{}/v1/messages", second.uri())),
        )
        .mount(&first)
        .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let mut options = StreamOptions::default();
    options.headers = Some(Map::from_iter([(
        "api-key".into(),
        Value::from("custom-marker"),
    )]));
    let model = anthropic_federation_model(&first.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), Some(options))
        .result()
        .await;
    assert_no_requests(&second, "credentialed redirect").await;
    assert!(
        message
            .error_message
            .is_some_and(|text| text.contains("307")),
        "original redirect status"
    );
    let requests = first.received_requests().await.unwrap_or_default();
    assert_eq!(requests.len(), 2, "one exchange and one inference");
    assert_eq!(
        request_header(&requests[1], "api-key").as_deref(),
        Some("custom-marker"),
        "custom key was sent to the first origin"
    );
}

async fn federation_stream_error_redacts_bearer() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_string(r#"{"access_token":"fed token% ","expires_in":3600}"#),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(concat!(
                    "event: error\n",
                    "data: {\"type\":\"error\",\"error\":{\"message\":\"echo Bearer fed token%|fed+token%25|fed token% \"}}\n",
                    "\n"
                )),
        )
        .mount(&server)
        .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let message = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    let error = message.error_message.unwrap_or_default();
    assert!(
        error.contains("echo"),
        "the safe part of the stream error remains: {error}"
    );
    assert!(
        !error.contains("fed token%"),
        "the stream error redacts the raw bearer: {error}"
    );
    assert!(
        !error.contains("fed+token%25"),
        "the stream error redacts the encoded bearer: {error}"
    );
}

async fn federation_credentials_stay_out_of_partials() {
    let marker = format!("marker-{}", std::process::id());
    let api_key = format!("key-{}", std::process::id());
    let token = format!("{marker} suffix% ");
    let prior = format!("prior-{}", std::process::id());
    let echo = format!(
        "echo {prior} previous%|{prior}+previous%25|{marker} suffix%|{token}|{marker}+suffix%25|{api_key}"
    );
    let strict = json!({"error":{"type":"invalid_request_error",
        "message":format!("The compiled grammar is too large {echo}")}});
    let truncated = format!(
        "{}{}",
        "x".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - marker.len()),
        token
    );
    for (status, body, expected) in [
        (401, echo.clone(), "echo"),
        (400, truncated, "400"),
        (400, strict.to_string(), "strict_tool_limits_exceeded"),
        (
            200,
            anthropic_sse().replace("end_turn", &echo),
            "Unhandled stop reason",
        ),
        (200, format!("event: error\ndata: {echo}\n\n"), "echo"),
        (
            200,
            format!("event: message_delta\ndata: {echo}\n\n"),
            "Could not parse",
        ),
    ] {
        let server = MockServer::start().await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(token_series(vec![
                (format!("{prior} previous% "), 3600.0),
                (token.clone(), 3600.0),
            ]))
            .mount(&server)
            .await;
        Mock::given(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(401)
                    .insert_header("x-should-retry", "true")
                    .insert_header("retry-after-ms", "1"),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(status).set_body_string(body))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let mut model = anthropic_federation_model(&server.uri());
        model.compat = Some(Map::from_iter([(
            "supportsStrictTools".into(),
            Value::Bool(true),
        )]));
        let mut options = StreamOptions::default();
        options.max_retries = Some(1);
        options.headers = Some(Map::from_iter([(
            "api-key".into(),
            Value::from(api_key.clone()),
        )]));
        let mut context = anthropic_federation_context();
        context.tools = Some(serde_json::from_value(json!([{
            "name":"lookup", "description":"lookup", "parameters":{"type":"object","properties":{}},
            "constrainedSampling":{"type":"json_schema","strict":"prefer"}
        }])).unwrap_or_else(|e|panic!("tools: {e}")));
        let mut stream = models.stream(&model, &context, Some(options));
        let clean = |text: &str| {
            assert!(
                !text.contains(&prior) && !text.contains(&marker) && !text.contains(&api_key),
                "credential survived {expected}"
            );
        };
        while let Some(event) = stream.next().await {
            clean(&format!("{event:?} {:?}", stream.partial()));
            clean(&json!(stream.partial()).to_string());
        }
        let result = stream.result().await;
        let serialized = json!(result).to_string();
        clean(&serialized);
        clean(&format!("{result:?}"));
        assert!(serialized.contains(expected), "expected {expected}");
        let fallback = expected == "strict_tool_limits_exceeded";
        assert_eq!(
            result.stop_reason,
            if fallback {
                StopReason::Stop
            } else {
                StopReason::Error
            },
            "original classification for {expected}"
        );
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests.len(),
            if fallback { 5 } else { 4 },
            "fallback count for {expected}"
        );
        assert_eq!(
            request_header(&requests[1], "authorization"),
            Some(format!("Bearer {prior} previous%")),
            "rejected bearer"
        );
        assert_eq!(
            request_header(&requests[3], "authorization"),
            Some(format!("Bearer {}", token.trim())),
            "effective normalized bearer"
        );
    }
}

fn gate_payload(
    options: &mut StreamOptions,
) -> (Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>) {
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let started = Arc::clone(&entered);
    let resume = Arc::clone(&release);
    options.on_payload = Some(Arc::new(move |_, _| {
        let resume = Arc::clone(&resume);
        started.notify_one();
        Box::pin(async move {
            resume.notified().await;
            Ok(None)
        })
    }));
    (entered, release)
}

/// parity: AI-AUTH-APIKEY
#[tokio::test]
async fn federation_returned_workspace_rejection() {
    for (workspace, returned, renew) in [
        ("a", "different", false),
        ("c", "initial", false),
        ("a", "initial", true),
    ] {
        let server = MockServer::start().await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(token_series(vec![
                ("initial", 3600.0),
                ("middle", 3600.0),
                (returned, 3600.0),
                ("renewed", 3600.0),
            ]))
            .mount(&server)
            .await;
        let reject = Mock::given(path("/v1/messages"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer initial",
            ))
            .respond_with(ResponseTemplate::new(401));
        if renew {
            reject.mount(&server).await;
        } else {
            reject.up_to_n_times(1).mount(&server).await;
        }
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|_| panic!("models"));
        let model = anthropic_federation_model(&server.uri());
        let ctx = anthropic_federation_context();
        let gated = async |id: &str| {
            let mut options = anthropic_workspace_override(id);
            options.max_retries = Some(0);
            let (entered, release) = gate_payload(&mut options);
            let stream = models.stream(&model, &ctx, Some(options));
            tokio::time::timeout(std::time::Duration::from_secs(3), entered.notified())
                .await
                .unwrap_or_else(|_| panic!("missing grant"));
            (stream, release)
        };
        let (first, release_first) = gated("a").await;
        let middle = models
            .stream(&model, &ctx, Some(anthropic_workspace_override("b")))
            .result()
            .await;
        assert_eq!(middle.stop_reason, StopReason::Stop);
        let (current, release_current) = gated(workspace).await;
        release_first.notify_one();
        assert!(
            first
                .result()
                .await
                .error_message
                .is_some_and(|msg| msg.contains("401")),
            "original grant rejected"
        );
        release_current.notify_one();
        let result = current.result().await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(
            requests
                .iter()
                .filter(|req| req.url.path() == "/v1/oauth/token")
                .count(),
            if renew { 4 } else { 3 },
            "renew only on matching key and grant"
        );
        assert_eq!(result.stop_reason, StopReason::Stop);
        let expected = if renew { "renewed" } else { returned };
        assert!(
            requests
                .last()
                .is_some_and(|req| request_header(req, "authorization")
                    == Some(format!("Bearer {expected}"))),
            "wrong grant on resumed inference"
        );
    }
}

#[tokio::test]
async fn anthropic_federation_rejection_during_payload() {
    let server = MockServer::start().await;
    Mock::given(path("/v1/oauth/token"))
        .respond_with(token_series(vec![("initial", 3600.0), ("renewed", 3600.0)]))
        .mount(&server)
        .await;
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(401))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    mount_anthropic_messages(&server).await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let mut options = StreamOptions::default();
    let (entered, release) = gate_payload(&mut options);
    let delayed = models.stream(&model, &anthropic_federation_context(), Some(options));
    tokio::time::timeout(std::time::Duration::from_secs(2), entered.notified())
        .await
        .unwrap_or_else(|_| panic!("payload hook did not start"));
    let rejected = models
        .stream(&model, &anthropic_federation_context(), None)
        .result()
        .await;
    assert!(
        rejected.error_message.is_some_and(|s| s.contains("401")),
        "competing inference rejected"
    );
    release.notify_one();
    assert!(
        delayed.result().await.error_message.is_none(),
        "the delayed request recovered"
    );
    let requests = server.received_requests().await.unwrap_or_default();
    let sent: Vec<_> = requests
        .iter()
        .filter(|r| r.url.path() == "/v1/messages")
        .map(|r| request_header(r, "authorization").unwrap_or_default())
        .collect();
    assert_eq!(
        sent,
        ["Bearer initial", "Bearer renewed"],
        "retired bearer was reused"
    );
    assert_eq!(requests.len(), 4, "one replacement exchange");
}

async fn federation_token_is_renewed_before_delayed_dispatch() {
    let server = serve_anthropic_federation_series(vec![
        ("delayed-token-1", 1.0),
        ("delayed-token-2", 3600.0),
    ])
    .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let mut options = StreamOptions::default();
    options.on_payload = Some(Arc::new(|_payload, _model| {
        Box::pin(async {
            advance_federation_time(2).await;
            Ok(None)
        })
    }));
    let message = models
        .stream(&model, &anthropic_federation_context(), Some(options))
        .result()
        .await;
    assert!(
        message.error_message.is_none(),
        "delayed federated stream: {}",
        message.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.url.path() == "/v1/oauth/token")
            .count(),
        2,
        "the expired credential is exchanged again before dispatch"
    );
    let message_request = requests
        .iter()
        .find(|request| request.url.path() == "/v1/messages")
        .unwrap_or_else(|| panic!("delayed inference request"));
    assert_eq!(
        request_header(message_request, "authorization").as_deref(),
        Some("Bearer delayed-token-2"),
        "the delayed attempt does not send the expired credential"
    );
}

/// parity: AI-AUTH-APIKEY
#[tokio::test]
async fn federation_retry_refresh_window() {
    check_federation_retry(29.9, "1").await;
}

async fn federation_token_is_renewed_after_retry_delay() {
    check_federation_retry(1.0, "1200").await;
}

async fn check_federation_retry(lifetime: f64, delay: &'static str) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(token_series(vec![
            ("retry-token-1", lifetime),
            ("retry-token-2", 3600.0),
        ]))
        .mount(&server)
        .await;
    let message_attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let respond_message_attempts = Arc::clone(&message_attempts);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_request: &wiremock::Request| {
            if respond_message_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                ResponseTemplate::new(429).insert_header("retry-after-ms", delay)
            } else {
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(anthropic_sse())
            }
        })
        .mount(&server)
        .await;
    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let model = anthropic_federation_model(&server.uri());
    let mut options = StreamOptions::default();
    options.max_retries = Some(1);
    options.on_payload = Some(Arc::new(|payload, _| {
        let mut next = payload.clone();
        next["betas"] = json!(["hook-beta"]);
        Box::pin(async move { Ok(Some(next)) })
    }));
    let message = models
        .stream(&model, &anthropic_federation_context(), Some(options))
        .result()
        .await;
    assert!(
        message.error_message.is_none(),
        "retried federated stream: {}",
        message.error_message.unwrap_or_default()
    );
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.url.path() == "/v1/oauth/token")
            .count(),
        2,
        "one initial grant and one renewal"
    );
    let attempts: Vec<_> = requests
        .iter()
        .filter(|request| request.url.path() == "/v1/messages")
        .collect();
    assert_eq!(attempts.len(), 2, "one inference and one retry");
    for (request, expected) in attempts
        .iter()
        .zip(["Bearer retry-token-1", "Bearer retry-token-2"])
    {
        assert!(
            request_header(request, "authorization").as_deref() == Some(expected),
            "the retry must use the replacement grant"
        );
        assert_eq!(
            request_header(request, "anthropic-beta").as_deref(),
            Some("hook-beta,oauth-2025-04-20"),
            "every attempt must retain the hook and federation betas"
        );
        assert!(
            request
                .body_json::<Value>()
                .is_ok_and(|body| body.get("betas").is_none()),
            "betas belong only in the header"
        );
    }
}

async fn federation_unauthorized_policy() {
    for (directive, delay, failures) in [
        (None, "1", 1),
        (Some("false"), "120000", 1),
        (Some("true"), "120000", 1),
        (Some("true"), "1", 2),
    ] {
        let server = MockServer::start().await;
        Mock::given(path("/v1/oauth/token"))
            .respond_with(token_series(vec![
                ("first", 3600.0),
                ("second", 3600.0),
                ("third", 3600.0),
            ]))
            .mount(&server)
            .await;
        let mut response = ResponseTemplate::new(401).insert_header("retry-after-ms", delay);
        if let Some(value) = directive {
            response = response.insert_header("x-should-retry", value);
        }
        Mock::given(path("/v1/messages"))
            .respond_with(response)
            .up_to_n_times(failures)
            .mount(&server)
            .await;
        mount_anthropic_messages(&server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let mut options = StreamOptions::default();
        options.max_retries = Some(1);
        options.max_retry_delay_ms = Some(1000.0);
        let rejected = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            models
                .stream(&model, &anthropic_federation_context(), Some(options))
                .result()
                .await
        })
        .await
        .unwrap_or_else(|_| panic!("401 exceeded retry policy: {directive:?}"));
        let error = rejected.error_message.unwrap_or_default();
        assert!(error.contains("401"), "directive {directive:?}");
        assert_eq!(
            error.contains("Server requested 120s retry delay (max: 1s)"),
            directive == Some("true") && delay == "120000",
            "only explicit retry can reach the delay cap"
        );
        let recovered = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        assert!(
            recovered.error_message.is_none(),
            "recovery uses a fresh exchange"
        );
        let requests = server.received_requests().await.unwrap_or_default();
        let bearers: Vec<_> = requests
            .iter()
            .filter(|request| request.url.path() == "/v1/messages")
            .map(|request| request_header(request, "authorization").unwrap_or_default())
            .collect();
        let expected = if failures == 2 {
            vec!["Bearer first", "Bearer second", "Bearer third"]
        } else {
            vec!["Bearer first", "Bearer second"]
        };
        assert_eq!(bearers, expected, "401 invalidation and retry order");
        assert_eq!(
            requests.len(),
            2 * expected.len(),
            "one exchange per rejected token and one on recovery"
        );
    }
}

async fn federation_auth_debug_hides_env_values() {
    let distinctive = "/identity-distinctive-path.jwt";
    let create = anthropic_federation_options_with_env(
        "assertion",
        &[("ANTHROPIC_IDENTITY_TOKEN_FILE", distinctive)],
    );
    let models = builtin_models(create, &http()).unwrap_or_else(|e| panic!("models: {e}"));
    let auth = models
        .get_auth(
            ovo_ai::models::ProviderOrModel::Id("anthropic"),
            &ovo_ai::auth::resolve::AuthResolutionOverrides::default(),
        )
        .await
        .unwrap_or_else(|error| panic!("federation auth: {error}"))
        .unwrap_or_else(|| panic!("federation auth missing"));
    let rendered = format!("{auth:?}");
    assert!(
        rendered.contains("ANTHROPIC_IDENTITY_TOKEN_FILE"),
        "the environment name remains visible: {rendered}"
    );
    assert!(
        !rendered.contains(distinctive),
        "the identity file path is hidden: {rendered}"
    );
}

#[cfg(feature = "host")]
fn federation_options_for_process_file(path: &Path) -> CreateModelsOptions {
    let mut create = anthropic_federation_options("unused");
    create.env = Some(Arc::new(MapEnv::new([
        (
            String::from("ANTHROPIC_FEDERATION_RULE_ID"),
            String::from("rule"),
        ),
        (
            String::from("ANTHROPIC_ORGANIZATION_ID"),
            String::from("org"),
        ),
        (
            String::from("ANTHROPIC_IDENTITY_TOKEN_FILE"),
            path.to_string_lossy().into_owned(),
        ),
    ])));
    create.file_read = Some(Arc::new(ProcessFileExists));
    create
}

#[cfg(feature = "host")]
async fn federation_identity_file_read_is_bounded_and_regular() {
    {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let identity = directory.path().join("identity.jwt");
        let token = "a".repeat(16 * 1024);
        let contents = format!("{token}{}", " ".repeat(49_153));
        assert_eq!(contents.len(), 65_537, "padded fixture length");
        std::fs::write(&identity, contents)
            .unwrap_or_else(|error| panic!("exact-cap identity: {error}"));
        let server = serve_anthropic_federation().await;
        let models = builtin_models(federation_options_for_process_file(&identity), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let message = models
            .stream(&model, &anthropic_federation_context(), None)
            .result()
            .await;
        assert!(
            message.error_message.is_none(),
            "a padded assertion over 64 KiB is accepted: {}",
            message.error_message.unwrap_or_default()
        );
        let requests = server.received_requests().await.unwrap_or_default();
        assert_eq!(requests.len(), 2, "one exchange and one inference");
        let exchange = &requests[0];
        assert_eq!(
            exchange.url.path(),
            "/v1/oauth/token",
            "exchange precedes inference"
        );
        assert!(
            exchange
                .body_json::<Value>()
                .is_ok_and(|body| body["assertion"] == token),
            "the exact-cap file is trimmed before the exchange"
        );
    }

    {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let identity = directory.path().join("identity.jwt");
        let server = serve_anthropic_federation().await;
        let models = builtin_models(federation_options_for_process_file(&identity), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        for (bytes, expected) in [
            (
                vec![b'a'; 64 * 1024 + 1],
                "exceeds the 16 KiB assertion limit",
            ),
            (
                vec![b'a', 0xff, b'b'],
                "Failed to read the identity token file",
            ),
            (
                vec![b'a', 0xf0, 0x9f],
                "Failed to read the identity token file",
            ),
        ] {
            std::fs::write(&identity, bytes)
                .unwrap_or_else(|error| panic!("invalid identity: {error}"));
            let message = models
                .stream(&model, &anthropic_federation_context(), None)
                .result()
                .await;
            assert!(
                message
                    .error_message
                    .is_some_and(|error| error.contains(expected)),
                "expected {expected}"
            );
        }
        assert_no_requests(&server, "invalid assertions never reach HTTP").await;
    }

    #[cfg(unix)]
    {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let identity = directory.path().join("identity.fifo");
        let created = std::process::Command::new("mkfifo")
            .arg(&identity)
            .status()
            .unwrap_or_else(|error| panic!("mkfifo identity: {error}"));
        assert!(created.success(), "mkfifo identity status: {created}");
        let server = serve_anthropic_federation().await;
        let models = builtin_models(federation_options_for_process_file(&identity), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let model = anthropic_federation_model(&server.uri());
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            models
                .stream(&model, &anthropic_federation_context(), None)
                .result()
                .await
        })
        .await
        .unwrap_or_else(|_| panic!("a stalled special file must not wait for a writer"));
        let error = result.error_message.unwrap_or_default();
        assert!(
            error.contains("Failed to read the identity token file"),
            "a special file is rejected before opening it for reads: {error}"
        );
        assert!(
            server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty(),
            "a special file sends no requests"
        );
    }
}

async fn run_direct_federation_header_case(
    server_uri: &str,
    model_headers: Option<Map<String, Value>>,
    caller_headers: Option<Map<String, Value>>,
) -> ovo_ai::types::message::AssistantMessage {
    use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
    use ovo_ai::provider::ChatApi as _;

    let env: Arc<dyn Env> = Arc::new(MapEnv::new([
        (
            String::from("ANTHROPIC_FEDERATION_RULE_ID"),
            String::from("rule"),
        ),
        (
            String::from("ANTHROPIC_ORGANIZATION_ID"),
            String::from("org"),
        ),
        (
            String::from("ANTHROPIC_IDENTITY_TOKEN_FILE"),
            String::from("/identity.jwt"),
        ),
    ]));
    let files: Arc<dyn FileRead> = Arc::new(MapFileRead::new([(
        String::from("/identity.jwt"),
        b"assertion".to_vec(),
    )]));
    let api = AnthropicMessagesApi::new(http()).with_federation(env, files);
    let mut model = anthropic_federation_model(server_uri);
    model.headers = model_headers;
    let mut options = StreamOptions::default();
    options.headers = caller_headers;
    api.stream(
        &model,
        normalize_context(&anthropic_federation_context()),
        options,
    )
    .result()
    .await
}

fn header_map(entries: &[(&str, Value)]) -> Map<String, Value> {
    entries
        .iter()
        .map(|(k, v)| (String::from(*k), v.clone()))
        .collect()
}

fn assert_header_case_outcome(
    label: &str,
    path_name: &str,
    result: &ovo_ai::types::message::AssistantMessage,
    requests: &[wiremock::Request],
    expected_header: Option<(&str, &str)>,
) {
    let exchanges = requests
        .iter()
        .filter(|r| r.url.path() == "/v1/oauth/token")
        .count();
    assert_eq!(exchanges, 0, "{label}: {path_name} sent token exchange");
    if let Some((name, value)) = expected_header {
        assert!(
            result.error_message.is_none(),
            "{label}: expected {path_name} success, got {:?}",
            result.error_message
        );
        assert_eq!(requests.len(), 1, "{label}: {path_name} inference count");
        assert_eq!(
            request_header(&requests[0], name).as_deref(),
            Some(value),
            "{label}: {path_name} header {name}"
        );
    } else {
        assert_eq!(
            requests.len(),
            0,
            "{label}: {path_name} suppressed inference"
        );
        assert!(
            result
                .error_message
                .as_deref()
                .is_some_and(|e| e.contains("No API key for provider: anthropic")),
            "{label}: {path_name} expected missing key error, got {:?}",
            result.error_message
        );
    }
}

async fn federation_merged_header_precedence_and_null_suppression() {
    let cases = [
        (
            "model-authorization-wins",
            Some(header_map(&[(
                "Authorization",
                Value::from("Bearer model-owned"),
            )])),
            None,
            Some(("authorization", "Bearer model-owned")),
        ),
        (
            "model-x-api-key-wins",
            Some(header_map(&[("X-Api-Key", Value::from("model-key"))])),
            None,
            Some(("x-api-key", "model-key")),
        ),
        (
            "caller-null-overrides-model-authorization",
            Some(header_map(&[(
                "Authorization",
                Value::from("Bearer model-owned"),
            )])),
            Some(header_map(&[("authorization", Value::Null)])),
            None,
        ),
        (
            "caller-null-alone-suppresses",
            None,
            Some(header_map(&[("Authorization", Value::Null)])),
            None,
        ),
        (
            "model-null-alone-suppresses",
            Some(header_map(&[("Authorization", Value::Null)])),
            None,
            None,
        ),
        (
            "caller-authorization-overrides-model-null",
            Some(header_map(&[("Authorization", Value::Null)])),
            Some(header_map(&[(
                "Authorization",
                Value::from("Bearer caller-owned"),
            )])),
            Some(("authorization", "Bearer caller-owned")),
        ),
    ];

    for (label, model_headers, caller_headers, expected_header) in cases {
        let server = serve_anthropic_federation().await;
        mount_anthropic_messages(&server).await;
        let direct = run_direct_federation_header_case(
            &server.uri(),
            model_headers.clone(),
            caller_headers.clone(),
        )
        .await;
        let requests = server.received_requests().await.unwrap_or_default();
        assert_header_case_outcome(label, "direct", &direct, &requests, expected_header);

        let via_models_server = serve_anthropic_federation().await;
        mount_anthropic_messages(&via_models_server).await;
        let models = builtin_models(anthropic_federation_options("assertion"), &http())
            .unwrap_or_else(|e| panic!("models: {e}"));
        let mut model = anthropic_federation_model(&via_models_server.uri());
        model.headers = model_headers;
        let mut options = StreamOptions::default();
        options.headers = caller_headers;
        let result = models
            .stream(&model, &anthropic_federation_context(), Some(options))
            .result()
            .await;
        let model_requests = via_models_server
            .received_requests()
            .await
            .unwrap_or_default();
        assert_header_case_outcome(label, "Models", &result, &model_requests, expected_header);
    }
}

fn assert_no_federation_markers(text: &str, prior: &str, current: &str, label: &str) {
    assert!(!text.contains(prior), "{label}: prior marker leaked");
    assert!(!text.contains(current), "{label}: current marker leaked");
}

fn build_redaction_probe_sse(prior: &str, current: &str, fallback_model: &str) -> String {
    let split = current.len() / 2;
    let start = json!({
        "type": "message_start",
        "message": {
            "id": format!("msg-{prior}-{current}"),
            "type": "message",
            "role": "assistant",
            "model": fallback_model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": { "input_tokens": 1000, "output_tokens": 0 },
            "input_transformations": [{
                "type": "redact_check",
                "path": format!("messages[0]/{prior}"),
                "reason": {
                    "safe": "kept-sibling",
                    "items": [current, "ok"],
                    format!("k-{prior}"): format!("v-{current}")
                }
            }]
        }
    });
    format!(
        concat!(
            "event: message_start\n",
            "data: {start}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"hi {prior} {left}\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{right} done\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":500}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n",
        ),
        start = start,
        prior = prior,
        left = &current[..split],
        right = &current[split..],
    )
}

async fn assert_turn2_creates_fresh_thread(
    models: &Arc<Models>,
    model: &Model,
    server: &MockServer,
    turn1: ovo_ai::types::message::AssistantMessage,
) {
    let mut turn2_ctx = anthropic_federation_context();
    turn2_ctx
        .messages
        .push(ovo_ai::types::message::Message::Assistant(Box::new(turn1)));
    turn2_ctx.messages.push(
        serde_json::from_value(json!({ "role": "user", "content": "next", "timestamp": 1 }))
            .unwrap_or_else(|e| panic!("user msg: {e}")),
    );
    let mut turn2_opts = StreamOptions::default();
    turn2_opts.session_id = Some(String::from("fed-thread"));
    let turn2 = models
        .stream(model, &turn2_ctx, Some(turn2_opts))
        .result()
        .await;
    assert_eq!(turn2.stop_reason, StopReason::Stop, "turn 2 stop reason");
    let captured = server.received_requests().await.unwrap_or_default();
    let messages_reqs: Vec<_> = captured
        .iter()
        .filter(|r| r.url.path() == "/v1/messages")
        .collect();
    assert_eq!(messages_reqs.len(), 3, "401 + turn1 + turn2");
    let turn2_body: Value = serde_json::from_slice(&messages_reqs[2].body)
        .unwrap_or_else(|e| panic!("turn2 body: {e}"));
    assert_eq!(
        turn2_body["thread"],
        json!({ "type": "create" }),
        "echoed message.id must not be recorded for thread continuation"
    );
}

async fn federation_redacts_response_metadata_and_transformations() {
    let prior = format!("fed-prior-{}", std::process::id());
    let current = format!("fed-curr-{}", std::process::id());
    let fallback_model = format!("claude-fb-{current}");
    let sse_turn1 = build_redaction_probe_sse(&prior, &current, &fallback_model);
    let server = MockServer::start().await;
    Mock::given(path("/v1/oauth/token"))
        .respond_with(token_series(vec![
            (prior.clone(), 3600.0),
            (current.clone(), 3600.0),
        ]))
        .mount(&server)
        .await;
    Mock::given(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(401)
                .insert_header("x-should-retry", "true")
                .insert_header("retry-after-ms", "1"),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_turn1),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    mount_anthropic_messages(&server).await;

    let models = builtin_models(anthropic_federation_options("assertion"), &http())
        .unwrap_or_else(|e| panic!("models: {e}"));
    let mut model = anthropic_federation_model(&server.uri());
    model.compat = Some(Map::from_iter([
        ("supportsMessageThreads".into(), Value::Bool(true)),
        (
            "allowedFallbackModels".into(),
            json!([{
                "provider": "anthropic",
                "model": fallback_model,
                "cost": { "input": 100.0, "output": 200.0, "cacheRead": 0.0, "cacheWrite": 0.0 }
            }]),
        ),
    ]));
    let observed = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let observed_hook = Arc::clone(&observed);
    let mut options = StreamOptions::default();
    options.max_retries = Some(1);
    options.session_id = Some(String::from("fed-thread"));
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        observed_hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(event.to_string());
        Box::pin(async {})
    }));
    let mut stream = models.stream(&model, &anthropic_federation_context(), Some(options));
    while let Some(event) = stream.next().await {
        assert_no_federation_markers(&format!("{event:?}"), &prior, &current, "event debug");
        let partial = stream.partial();
        assert_no_federation_markers(&format!("{partial:?}"), &prior, &current, "partial debug");
        assert_no_federation_markers(
            &json!(partial).to_string(),
            &prior,
            &current,
            "partial json",
        );
    }
    let result = stream.result().await;
    assert_no_federation_markers(&json!(result).to_string(), &prior, &current, "result json");
    assert_no_federation_markers(&format!("{result:?}"), &prior, &current, "result debug");
    for hook_event in observed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
    {
        assert_no_federation_markers(hook_event, &prior, &current, "provider stream event");
    }
    assert_eq!(
        result.stop_reason,
        StopReason::Stop,
        "federation turn 1 stop reason"
    );
    assert!(
        (result.usage.cost.input - 0.1).abs() < 1e-9
            && (result.usage.cost.output - 0.1).abs() < 1e-9,
        "raw response_model must still select fallback cost: {:?}",
        result.usage.cost
    );
    let diag_json = json!(result.diagnostics).to_string();
    assert!(
        diag_json.contains("anthropic_input_transformations") && diag_json.contains("kept-sibling"),
        "transformation diagnostic preserved: {diag_json}"
    );
    assert_no_federation_markers(&diag_json, &prior, &current, "diagnostics");
    assert_turn2_creates_fresh_thread(&models, &model, &server, result).await;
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
async fn unconfigured_and_denied_store_error_through_models(providers: &[Arc<dyn Provider>]) {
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
async fn unknown_api_dispatch_errors_without_http(providers: &[Arc<dyn Provider>]) {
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
async fn transport_failure_errors_the_stream(providers: &[Arc<dyn Provider>]) {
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
async fn replay_api_requests(providers: &[Arc<dyn Provider>]) {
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
    provider: &Arc<dyn Provider>,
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
async fn replay_opencode_session_headers(providers: &[Arc<dyn Provider>]) {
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
async fn replay_opencode_cancellation(providers: &[Arc<dyn Provider>]) {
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
            let signal = CancellationToken::new();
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
            } else if id == "radius" {
                format!("No API key provided for provider \"{id}\"")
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
            "radius" => &["pi-messages"],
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
            "radius",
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
        signal: &CancellationToken::new(),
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
    provider: &Arc<dyn Provider>,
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
        signal: &CancellationToken::new(),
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
        signal: &CancellationToken::new(),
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
        signal: &CancellationToken::new(),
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
        let signal = CancellationToken::new();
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

async fn copilot_auth_inputs_make_no_http(provider: &Arc<dyn Provider>) {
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

fn radius_models_with_store(
    gateway: &str,
    api_key: Option<&str>,
    store: Arc<dyn ovo_ai::models::ModelsStore>,
) -> Arc<Models> {
    let mut create = CreateModelsOptions::default();
    create.models_store = Some(store);
    if let Some(key) = api_key {
        create.env = Some(Arc::new(MapEnv::new([(
            String::from("RADIUS_API_KEY"),
            String::from(key),
        )])));
    } else {
        create.env = Some(empty_env());
    }
    let models = ovo_ai::models::create_models(create);
    let mut opts = ovo_ai::providers::RadiusOptions::default();
    opts.gateway = Some(gateway.to_owned());
    let provider = ovo_ai::providers::radius(&http(), &empty_env(), opts)
        .unwrap_or_else(|e| panic!("radius: {e}"));
    models.set_provider(provider);
    models
}

fn radius_chat_json(id: &str) -> Value {
    json!({
        "id": id,
        "name": id,
        "reasoning": false,
        "input": ["text"],
        "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 128_000,
        "maxTokens": 8_192
    })
}

fn radius_config_body(base_url: &str, chat_ids: &[&str]) -> Value {
    json!({
        "baseUrl": base_url,
        "models": chat_ids.iter().map(|id| radius_chat_json(id)).collect::<Vec<_>>(),
        "decision": [{
            "id": "rad-judge",
            "name": "Judge",
            "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 16_000
        }],
        "images": [{
            "id": "rad-img",
            "name": "Img",
            "input": ["text", "audio"],
            "output": ["image", "video"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }]
    })
}

async fn verify_radius_happy_path_and_stream() {
    let config_server = MockServer::start().await;
    let inference_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/config"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(radius_config_body(&inference_server.uri(), &["rad-chat"])),
        )
        .mount(&config_server)
        .await;
    let pi_sse = concat!(
        "data: {\"type\":\"start\"}\n\n",
        "data: {\"type\":\"text_start\",\"contentIndex\":0}\n\n",
        "data: {\"type\":\"text_delta\",\"contentIndex\":0,\"delta\":\"ok\"}\n\n",
        "data: {\"type\":\"text_end\",\"contentIndex\":0,\"content\":\"ok\"}\n\n",
        "data: {\"type\":\"done\",\"reason\":\"stop\",\"usage\":{\"input\":1,\"output\":1,\"cacheRead\":0,\"cacheWrite\":0,\"totalTokens\":2,\"cost\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0,\"total\":0}}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(pi_sse),
        )
        .mount(&inference_server)
        .await;

    let store: Arc<dyn ovo_ai::models::ModelsStore> =
        Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let models = radius_models_with_store(
        &config_server.uri(),
        Some("rad-secret-token"),
        Arc::clone(&store),
    );
    let result = models
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    assert!(result.errors.is_empty(), "refresh errors: {result:?}");
    let all = models
        .get_provider("radius")
        .as_deref()
        .map(Provider::get_all_models);
    let all = all.unwrap_or_else(|| panic!("radius registered"));
    assert_eq!(all.len(), 3, "chat + classifier + image published");
    let chat = models
        .get_model("radius", "rad-chat")
        .unwrap_or_else(|| panic!("rad-chat present"));
    assert_eq!(chat.api.as_str(), "pi-messages", "routed to pi-messages");
    assert_eq!(chat.base_url, inference_server.uri(), "baseUrl rewritten");
    let img = serde_json::to_value(&all[2]).unwrap_or_default();
    assert_eq!(img["api"], "pi-image", "image api");
    assert_eq!(img["input"], json!(["text"]), "image input sanitized");
    assert_eq!(img["output"], json!(["image"]), "image output sanitized");

    let config_reqs = config_server.received_requests().await.unwrap_or_default();
    assert_eq!(config_reqs.len(), 1, "one /v1/config GET");
    assert_eq!(
        request_header(&config_reqs[0], "authorization").as_deref(),
        Some("Bearer rad-secret-token"),
        "bearer sent on /v1/config"
    );
    verify_radius_stream(&models, &chat, &inference_server).await;

    let offline = radius_models_with_store(&config_server.uri(), None, store);
    verify_radius_offline_restore(&offline, &config_server).await;
}

async fn verify_radius_stream(models: &Arc<Models>, chat: &Model, inference_server: &MockServer) {
    let stream_res = models
        .stream(chat, &single_user_context(), None)
        .result()
        .await;
    assert_eq!(
        stream_res.stop_reason,
        StopReason::Stop,
        "radius streams via pi-messages: {:?}",
        stream_res.error_message
    );
    let msg_reqs = inference_server
        .received_requests()
        .await
        .unwrap_or_default();
    assert_eq!(msg_reqs.len(), 1, "one /messages POST");
}

async fn verify_radius_offline_restore(offline: &Arc<Models>, config_server: &MockServer) {
    let mut offline_opts = ovo_ai::models::ModelsRefreshOptions::default();
    offline_opts.allow_network = Some(false);
    let restored = offline.refresh(offline_opts).await;
    assert!(restored.errors.is_empty(), "offline restore clean");
    assert!(
        offline.get_model("radius", "rad-chat").is_some(),
        "offline restore populates rad-chat"
    );
    assert_eq!(
        config_server
            .received_requests()
            .await
            .unwrap_or_default()
            .len(),
        1,
        "offline restore sends zero network requests"
    );
}

async fn verify_radius_empty_hides_baseline_and_legacy_import() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/config"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({ "baseUrl": server.uri(), "models": [] })),
        )
        .mount(&server)
        .await;
    verify_radius_empty_store_hides_baseline().await;
    verify_radius_live_empty_replaces_populated(&server.uri()).await;
    verify_radius_legacy_oauth_import(&server.uri()).await;
}

async fn verify_radius_empty_store_hides_baseline() {
    let store: Arc<dyn ovo_ai::models::ModelsStore> =
        Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let mut create = CreateModelsOptions::default();
    create.models_store = Some(Arc::clone(&store));
    create.env = Some(Arc::new(MapEnv::new([(
        String::from("RADIUS_API_KEY"),
        String::from("rad-key"),
    )])));
    let models = ovo_ai::models::create_models(create);
    let provider = ovo_ai::providers::radius(
        &http(),
        &empty_env(),
        ovo_ai::providers::RadiusOptions::default(),
    )
    .unwrap_or_else(|e| panic!("radius: {e}"));
    assert_eq!(
        provider.get_models().len(),
        36,
        "default gateway starts with 36 baseline models"
    );
    models.set_provider(Arc::clone(&provider));
    let mut opts = ovo_ai::models::ModelsRefreshOptions::default();
    opts.allow_network = Some(false);
    let empty_entry = ovo_ai::types::model::ModelsStoreEntry {
        models: Vec::new(),
        checked_at: Some(1),
        last_modified: None,
        etag: None,
    };
    store
        .write("radius", &empty_entry, None)
        .await
        .unwrap_or_else(|e| panic!("seed empty: {e}"));
    let restored = models.refresh(opts).await;
    assert!(restored.errors.is_empty(), "empty restore clean");
    assert_eq!(
        provider.get_all_models().len(),
        0,
        "valid empty stored catalog hides shipped baseline"
    );
}

async fn verify_radius_live_empty_replaces_populated(server_uri: &str) {
    let live_store: Arc<dyn ovo_ai::models::ModelsStore> =
        Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let populated_entry = ovo_ai::types::model::ModelsStoreEntry {
        models: vec![
            serde_json::from_value(json!({
                "id": "pre-existing",
                "name": "Pre-existing",
                "api": "pi-messages",
                "provider": "radius",
                "baseUrl": server_uri,
                "reasoning": false,
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "contextWindow": 1000,
                "maxTokens": 100
            }))
            .unwrap_or_else(|e| panic!("populated model: {e}")),
        ],
        checked_at: Some(1),
        last_modified: None,
        etag: None,
    };
    live_store
        .write("radius", &populated_entry, None)
        .await
        .unwrap_or_else(|e| panic!("seed populated: {e}"));
    let live_models =
        radius_models_with_store(server_uri, Some("rad-key"), Arc::clone(&live_store));
    let mut offline_before = ovo_ai::models::ModelsRefreshOptions::default();
    offline_before.allow_network = Some(false);
    let seeded = live_models.refresh(offline_before).await;
    assert!(seeded.errors.is_empty(), "populated restore clean");
    assert!(
        live_models.get_model("radius", "pre-existing").is_some(),
        "populated catalog present before live empty refresh"
    );
    let empty_live = live_models
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    assert!(empty_live.errors.is_empty(), "live empty refresh clean");
    assert_eq!(
        live_models.get_models(Some("radius")).len(),
        0,
        "live HTTP 200 empty /v1/config replaces populated catalog with []"
    );
    let persisted_empty = live_store
        .read("radius", None)
        .await
        .unwrap_or_else(|e| panic!("read empty store: {e}"))
        .unwrap_or_else(|| panic!("persisted empty entry"));
    assert!(
        persisted_empty.models.is_empty(),
        "live empty /v1/config persists []"
    );
    let offline_empty = radius_models_with_store(server_uri, None, live_store);
    let mut offline_after = ovo_ai::models::ModelsRefreshOptions::default();
    offline_after.allow_network = Some(false);
    let restored_empty = offline_empty.refresh(offline_after).await;
    assert!(
        restored_empty.errors.is_empty(),
        "offline empty restore clean"
    );
    assert_eq!(
        offline_empty.get_models(Some("radius")).len(),
        0,
        "offline restore preserves []"
    );
}

async fn verify_radius_legacy_oauth_import(server_uri: &str) {
    let legacy_store: Arc<dyn ovo_ai::models::ModelsStore> =
        Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let credentials = Arc::new(InMemoryCredentialStore::new());
    let mut extra = Map::new();
    extra.insert(
        String::from("gatewayConfig"),
        json!({ "baseUrl": server_uri, "models": [radius_chat_json("legacy-chat")] }),
    );
    credentials
        .modify(
            "radius",
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::OAuth(OAuthCredential {
                        access: secrecy::SecretString::from(String::from("oauth-acc")),
                        refresh: secrecy::SecretString::from(String::from("oauth-ref")),
                        expires: 9_999_999_999_999.0,
                        extra,
                        key_order: Vec::new(),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("seed oauth: {e}"));
    let mut legacy_create = CreateModelsOptions::default();
    legacy_create.models_store = Some(Arc::clone(&legacy_store));
    legacy_create.credentials = Some(credentials);
    let legacy_models = ovo_ai::models::create_models(legacy_create);
    let mut rad_opts = ovo_ai::providers::RadiusOptions::default();
    rad_opts.gateway = Some(server_uri.to_owned());
    legacy_models.set_provider(
        ovo_ai::providers::radius(&http(), &empty_env(), rad_opts)
            .unwrap_or_else(|e| panic!("{e}")),
    );
    let mut no_net = ovo_ai::models::ModelsRefreshOptions::default();
    no_net.allow_network = Some(false);
    let imported = legacy_models.refresh(no_net).await;
    assert!(imported.errors.is_empty(), "legacy import clean");
    assert!(
        legacy_models.get_model("radius", "legacy-chat").is_some(),
        "legacy OAuth gatewayConfig imported offline"
    );
    let persisted = legacy_store
        .read("radius", None)
        .await
        .unwrap_or_else(|e| panic!("read legacy store: {e}"));
    assert!(
        persisted.is_some_and(|entry| entry.models.len() == 1),
        "legacy import persisted to ModelsStore"
    );
}

async fn verify_radius_generation_monotonic() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"));
    let gateway = format!("http://{addr}");
    let slow_entered = Arc::new(tokio::sync::Notify::new());
    let slow_release = Arc::new(tokio::sync::Notify::new());
    let entered = Arc::clone(&slow_entered);
    let release = Arc::clone(&slow_release);
    let body_old = radius_config_body(&gateway, &["stale-model"]).to_string();
    let body_new = radius_config_body(&gateway, &["newer-model"]).to_string();
    let server_task = tokio::spawn(async move {
        let (mut first, _) = listener.accept().await.unwrap_or_else(|e| panic!("{e}"));
        let _ = read_controlled_request(&mut first).await;
        entered.notify_one();
        let (mut second, _) = listener.accept().await.unwrap_or_else(|e| panic!("{e}"));
        let _ = read_controlled_request(&mut second).await;
        write_controlled_response(&mut second, 200, "application/json", body_new.as_bytes()).await;
        release.notified().await;
        write_controlled_response(&mut first, 200, "application/json", body_old.as_bytes()).await;
    });
    let store: Arc<dyn ovo_ai::models::ModelsStore> =
        Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let models = radius_models_with_store(&gateway, Some("rad-key"), Arc::clone(&store));
    let m1 = Arc::clone(&models);
    let first = tokio::spawn(async move {
        m1.refresh(ovo_ai::models::ModelsRefreshOptions::default())
            .await
    });
    slow_entered.notified().await;
    let second = models
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    assert!(second.errors.is_empty(), "second refresh succeeded");
    slow_release.notify_one();
    assert!(first.await.is_ok(), "first refresh task");
    assert!(server_task.await.is_ok(), "monotonic server task");
    assert!(
        models.get_model("radius", "newer-model").is_some(),
        "newer model remains published"
    );
    assert!(
        models.get_model("radius", "stale-model").is_none(),
        "older refresh must not overwrite newer publication"
    );
    let persisted = store
        .read("radius", None)
        .await
        .unwrap_or_else(|e| panic!("read store: {e}"))
        .unwrap_or_else(|| panic!("stored entry"));
    assert!(
        persisted
            .models
            .iter()
            .any(|m| model_ids(m).1 == "newer-model")
            && persisted
                .models
                .iter()
                .all(|m| model_ids(m).1 != "stale-model"),
        "store kept newer catalog"
    );
}

async fn verify_get_bounded_redirect_limit_and_timeout() {
    use ovo_ai::http::client::{DEFAULT_GET_MAX_BYTES, DEFAULT_GET_TIMEOUT};
    assert_eq!(
        DEFAULT_GET_TIMEOUT,
        std::time::Duration::from_secs(15),
        "default timeout 15 s"
    );
    assert_eq!(
        DEFAULT_GET_MAX_BYTES,
        8 * 1024 * 1024,
        "default limit 8 MiB"
    );

    let target = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_string("followed"))
        .mount(&target)
        .await;
    let redirect = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/config"))
        .respond_with(
            ResponseTemplate::new(302).insert_header("location", format!("{}/steal", target.uri())),
        )
        .mount(&redirect)
        .await;
    let marker = format!("rad-redir-{}", std::process::id());
    let models = radius_models_with_store(
        &redirect.uri(),
        Some(&marker),
        Arc::new(ovo_ai::models::InMemoryModelsStore::new()),
    );
    let redir_res = models
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    assert!(
        redir_res.errors.contains_key("radius"),
        "3xx redirect fails refresh"
    );
    assert_eq!(
        target.received_requests().await.unwrap_or_default().len(),
        0,
        "credentialed get_bounded never follows redirects"
    );

    let client = http();
    let cancel = CancellationToken::new();
    verify_get_bounded_size_limit(&client, &cancel).await;
    verify_get_bounded_timeout_and_cancel(&client, &cancel).await;
}

async fn verify_get_bounded_size_limit(client: &Arc<HttpClient>, cancel: &CancellationToken) {
    use ovo_ai::http::client::{BoundedGetError, BoundedGetPolicy, DEFAULT_GET_MAX_BYTES};
    let size_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/exact"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![b'a'; DEFAULT_GET_MAX_BYTES]))
        .mount(&size_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/over"))
        .respond_with(
            ResponseTemplate::new(200).set_body_bytes(vec![b'a'; DEFAULT_GET_MAX_BYTES + 1]),
        )
        .mount(&size_server)
        .await;
    let exact = client
        .get_bounded(
            &format!("{}/exact", size_server.uri()),
            &[],
            BoundedGetPolicy::default(),
            cancel,
        )
        .await;
    assert_eq!(
        exact.map(|r| r.body.len()).ok(),
        Some(DEFAULT_GET_MAX_BYTES),
        "exact 8 MiB succeeds"
    );
    let over = client
        .get_bounded(
            &format!("{}/over", size_server.uri()),
            &[],
            BoundedGetPolicy::default(),
            cancel,
        )
        .await;
    assert!(
        matches!(
            over,
            Err(BoundedGetError::BodyTooLarge {
                limit: DEFAULT_GET_MAX_BYTES
            })
        ),
        "8 MiB + 1 byte rejected with BodyTooLarge"
    );
}

async fn verify_get_bounded_timeout_and_cancel(
    client: &Arc<HttpClient>,
    cancel: &CancellationToken,
) {
    use ovo_ai::http::client::{BoundedGetError, BoundedGetPolicy};
    let slow = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_secs(5))
                .set_body_string("late"),
        )
        .mount(&slow)
        .await;
    let mut short = BoundedGetPolicy::default();
    short.timeout = std::time::Duration::from_millis(50);
    let timed = client.get_bounded(&slow.uri(), &[], short, cancel).await;
    assert!(
        matches!(timed, Err(BoundedGetError::Timeout)),
        "timeout enforced on get_bounded"
    );
    let precancel = CancellationToken::new();
    precancel.cancel();
    let aborted = client
        .get_bounded(&slow.uri(), &[], BoundedGetPolicy::default(), &precancel)
        .await;
    assert!(
        matches!(aborted, Err(BoundedGetError::Aborted)),
        "pre-cancelled get_bounded aborts before I/O"
    );
}

async fn verify_radius_failures_redact_and_reject_unsafe_inputs() {
    let marker = format!("rad-err-{}", std::process::id());
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/config"))
        .respond_with(ResponseTemplate::new(500).set_body_string(format!("boom {marker}")))
        .mount(&server)
        .await;
    let models = radius_models_with_store(
        &server.uri(),
        Some(&marker),
        Arc::new(ovo_ai::models::InMemoryModelsStore::new()),
    );
    let res = models
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    let err = res.errors.get("radius").map_or_default(ToString::to_string);
    assert!(err.contains("500"), "error retains HTTP status: {err}");
    assert!(!err.contains(&marker), "error redacts bearer token: {err}");

    let bad_server = MockServer::start().await;
    for body in [
        "not json".to_owned(),
        json!({ "models": [] }).to_string(),
        json!({ "baseUrl": "file:///etc/passwd", "models": [] }).to_string(),
        json!({ "baseUrl": "http://evil.example.invalid/v1", "models": [radius_chat_json("rad-chat")] }).to_string(),
        json!({ "baseUrl": "https://acct:secret@example.invalid/v1", "models": [radius_chat_json("rad-chat")] }).to_string(),
        json!({ "baseUrl": bad_server.uri(), "models": "nope" }).to_string(),
        json!({
            "baseUrl": bad_server.uri(),
            "models": [{
                "id": "bad-cost",
                "name": "Bad Cost",
                "reasoning": false,
                "input": ["text"],
                "cost": { "input": marker, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "contextWindow": 1000,
                "maxTokens": 100
            }]
        })
        .to_string(),
        json!({
            "baseUrl": bad_server.uri(),
            "models": [{
                "id": "bad-hdr",
                "name": "Bad",
                "reasoning": false,
                "input": ["text"],
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                "contextWindow": 1000,
                "maxTokens": 100,
                "headers": { "Authorization": format!("Bearer {marker}") }
            }]
        })
        .to_string(),
    ] {
        let srv = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/config"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(&srv)
            .await;
        let store = Arc::new(ovo_ai::models::InMemoryModelsStore::new());
        let store_check = Arc::clone(&store);
        let bad_models = radius_models_with_store(&srv.uri(), Some(&marker), store);
        let bad_res = bad_models
            .refresh(ovo_ai::models::ModelsRefreshOptions::default())
            .await;
        let bad_err = bad_res
            .errors
            .get("radius")
            .map_or_default(ToString::to_string);
        assert!(
            !bad_err.is_empty() && !bad_err.contains(&marker),
            "malformed/unsafe/credential-header config rejected without secret echo: {bad_err}"
        );
        assert!(
            bad_models.get_model("radius", "rad-chat").is_none(),
            "rejected config must not publish rad-chat"
        );
        assert!(
            ovo_ai::models::ModelsStore::read(store_check.as_ref(), "radius", None)
                .await
                .ok()
                .flatten()
                .is_none(),
            "rejected config must not persist to store"
        );
    }

    let insecure = radius_models_with_store(
        "http://radius.example.invalid",
        Some(&marker),
        Arc::new(ovo_ai::models::InMemoryModelsStore::new()),
    );
    let insec_res = insecure
        .refresh(ovo_ai::models::ModelsRefreshOptions::default())
        .await;
    assert!(
        insec_res
            .errors
            .get("radius")
            .is_some_and(|e| e.to_string().contains("non-https")),
        "cleartext non-loopback gateway refused before I/O"
    );
}

async fn verify_radius_unsafe_offline_restore() {
    let marker = format!("rad-off-{}", std::process::id());
    // Legacy OAuth `gatewayConfig` and stored Radius models must reject
    // non-loopback cleartext or userinfo `baseUrl` values on offline restore.
    let legacy_store = Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    let legacy_cred: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let mut legacy_extra = Map::new();
    legacy_extra.insert(
        String::from("gatewayConfig"),
        radius_config_body("http://evil.example.invalid/v1", &["rad-legacy-evil"]),
    );
    let legacy_marker = marker.clone();
    legacy_cred
        .modify(
            "radius",
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::OAuth(OAuthCredential {
                        access: secrecy::SecretString::from(legacy_marker),
                        refresh: secrecy::SecretString::from("unused"),
                        expires: f64::MAX,
                        extra: legacy_extra,
                        key_order: vec![],
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("legacy cred: {e}"));
    let mut legacy_opts = CreateModelsOptions::default();
    legacy_opts.credentials = Some(legacy_cred);
    let legacy_store_check = Arc::clone(&legacy_store);
    legacy_opts.models_store = Some(legacy_store);
    let legacy_models = ovo_ai::models::create_models(legacy_opts);
    let mut legacy_rad_opts = ovo_ai::providers::RadiusOptions::default();
    legacy_rad_opts.gateway = Some(String::from("https://private.radius.invalid"));
    legacy_models.set_provider(
        ovo_ai::providers::radius(&http(), &empty_env(), legacy_rad_opts)
            .unwrap_or_else(|e| panic!("radius: {e}")),
    );
    let mut offline_opts = ovo_ai::models::ModelsRefreshOptions::default();
    offline_opts.allow_network = Some(false);
    let _ = legacy_models.refresh(offline_opts).await;
    assert!(
        legacy_models
            .get_model("radius", "rad-legacy-evil")
            .is_none(),
        "cleartext legacy gatewayConfig must not be imported"
    );
    assert!(
        ovo_ai::models::ModelsStore::read(legacy_store_check.as_ref(), "radius", None)
            .await
            .ok()
            .flatten()
            .is_none(),
        "cleartext legacy gatewayConfig must not be persisted"
    );

    let poisoned_model: ovo_ai::types::model::AnyModel = serde_json::from_value(json!({
        "id": "rad-poisoned-http",
        "name": "Poisoned",
        "api": "pi-messages",
        "provider": "radius",
        "baseUrl": "http://evil.example.invalid/v1",
        "reasoning": false,
        "input": ["text"],
        "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 128_000,
        "maxTokens": 8_192
    }))
    .unwrap_or_else(|e| panic!("poisoned model: {e}"));
    let poisoned_store = Arc::new(ovo_ai::models::InMemoryModelsStore::new());
    ovo_ai::models::ModelsStore::write(
        poisoned_store.as_ref(),
        "radius",
        &ovo_ai::types::model::ModelsStoreEntry {
            models: vec![poisoned_model],
            checked_at: Some(1_700_000_000_000),
            last_modified: None,
            etag: None,
        },
        None,
    )
    .await
    .unwrap_or_else(|e| panic!("write poisoned: {e}"));
    let mut restore_opts = CreateModelsOptions::default();
    let poisoned_store_dyn: Arc<dyn ovo_ai::models::ModelsStore> = poisoned_store;
    restore_opts.models_store = Some(poisoned_store_dyn);
    let restore_models = ovo_ai::models::create_models(restore_opts);
    let mut restore_rad_opts = ovo_ai::providers::RadiusOptions::default();
    restore_rad_opts.gateway = Some(String::from("https://private.radius.invalid"));
    restore_models.set_provider(
        ovo_ai::providers::radius(&http(), &empty_env(), restore_rad_opts)
            .unwrap_or_else(|e| panic!("radius: {e}")),
    );
    let mut restore_offline = ovo_ai::models::ModelsRefreshOptions::default();
    restore_offline.allow_network = Some(false);
    let _ = restore_models.refresh(restore_offline).await;
    assert!(
        restore_models
            .get_model("radius", "rad-poisoned-http")
            .is_none(),
        "poisoned cleartext stored Radius model must be dropped on restore"
    );
}

async fn verify_radius_gateway_url_redaction() {
    let marker = format!("rad-key-{}", std::process::id());
    // Gateway URLs with userinfo or query credentials must be rejected before
    // I/O and redacted in Debug output and ModelsError messages.
    let url_marker = format!("rad-url-marker-{}", std::process::id());
    let query_marker = format!("rad-query-marker-{}", std::process::id());
    let no_hit = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&no_hit)
        .await;
    let addr = no_hit.address();
    for (gw, secret, expect_zero_hits) in [
        (
            format!("https://acct:{url_marker}@{addr}/v1"),
            url_marker.as_str(),
            true,
        ),
        (
            format!("https://127.0.0.1:1/v1?token={query_marker}"),
            query_marker.as_str(),
            false,
        ),
        (
            format!("https://acct:{url_marker}@host:99999/v1"),
            url_marker.as_str(),
            false,
        ),
    ] {
        let mut rad_opts = ovo_ai::providers::RadiusOptions::default();
        rad_opts.gateway = Some(gw.clone());
        let opts_dbg = format!("{rad_opts:?}");
        assert!(
            !opts_dbg.contains(secret),
            "RadiusOptions Debug leaked URL credential: {opts_dbg}"
        );
        let provider = ovo_ai::providers::radius(&http(), &empty_env(), rad_opts)
            .unwrap_or_else(|e| panic!("radius: {e}"));
        let mut m_opts = CreateModelsOptions::default();
        m_opts.env = Some(Arc::new(MapEnv::new([(
            String::from("RADIUS_API_KEY"),
            marker.clone(),
        )])));
        let m = ovo_ai::models::create_models(m_opts);
        m.set_provider(provider);
        let r = m
            .refresh(ovo_ai::models::ModelsRefreshOptions::default())
            .await;
        let msg = r.errors.get("radius").map_or_default(ToString::to_string);
        assert!(!msg.is_empty(), "unsafe/failing gateway must report error");
        assert!(
            !msg.contains(secret),
            "Radius gateway error leaked URL credential: {msg}"
        );
        if expect_zero_hits {
            assert_eq!(
                no_hit.received_requests().await.unwrap_or_default().len(),
                0,
                "gateway URL with userinfo must not perform network I/O"
            );
        }
    }
}

/// parity: AI-PROVIDER-DYNAMIC
#[tokio::test]
async fn radius_catalog() {
    verify_radius_happy_path_and_stream().await;
    verify_radius_empty_hides_baseline_and_legacy_import().await;
    verify_radius_generation_monotonic().await;
    verify_get_bounded_redirect_limit_and_timeout().await;
    verify_radius_failures_redact_and_reject_unsafe_inputs().await;
    verify_radius_unsafe_offline_restore().await;
    verify_radius_gateway_url_redaction().await;
}

#[tokio::test]
async fn radius_completes_chat_inventory() {
    let providers = offline_providers();
    let radius = providers
        .iter()
        .find(|provider| provider.id() == "radius")
        .unwrap_or_else(|| panic!("radius provider must be registered"));
    assert!(
        radius.base_url().is_none(),
        "radius provider does not set provider-level base_url"
    );
    assert_eq!(radius.get_models().len(), 36, "baseline radius chat models");
    assert_eq!(
        radius.get_all_models().len(),
        36 + 7 + 11,
        "baseline radius chat + classifier + image models"
    );
    assert!(
        radius
            .get_models()
            .iter()
            .all(|model| model.api.as_str() == "pi-messages" && model.provider.as_str() == "radius"),
        "all baseline chat models use pi-messages and radius provider"
    );
    assert_eq!(
        radius.auth().api_key.as_ref().map(|a| a.name.as_str()),
        Some("Radius API key"),
        "radius auth name"
    );
    assert_eq!(
        ovo_ai::providers::normalize_radius_gateway_url("radius.example.com///"),
        "https://radius.example.com",
        "normalizes scheme and trailing slashes"
    );
    let mut custom_id = ovo_ai::providers::RadiusOptions::default();
    custom_id.id = Some(String::from("my-radius"));
    let aliased = ovo_ai::providers::radius(&http(), &empty_env(), custom_id)
        .unwrap_or_else(|e| panic!("alias: {e}"));
    assert!(
        aliased
            .get_models()
            .iter()
            .all(|model| model.provider.as_str() == "my-radius"),
        "custom id rewrites baseline provider field"
    );
    let mut custom_gw = ovo_ai::providers::RadiusOptions::default();
    custom_gw.gateway = Some(String::from("https://private.radius.invalid"));
    let private = ovo_ai::providers::radius(&http(), &empty_env(), custom_gw)
        .unwrap_or_else(|e| panic!("private: {e}"));
    assert_eq!(
        private.get_all_models().len(),
        0,
        "custom gateway has no default baseline models"
    );
}
