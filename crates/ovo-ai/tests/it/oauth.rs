//! `AI-AUTH-OAUTH` integration tests against loopback HTTP doubles and paused clocks.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED, UnparsedPublicKey};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::oauth::anthropic::{AnthropicEndpoints, anthropic_oauth_with_endpoints};
use ovo_ai::auth::oauth::callback_server::{CallbackParams, CallbackServer, CallbackServerOptions};
use ovo_ai::auth::oauth::github_copilot::{
    CopilotEndpoints, github_copilot_base_url, github_copilot_oauth_with_endpoints,
};
use ovo_ai::auth::oauth::google_ai_ultra::{
    GoogleAiUltraClient, GoogleAiUltraEndpoints, google_ai_ultra_oauth_with_endpoints,
};
use ovo_ai::auth::oauth::kimi_coding::kimi_coding_oauth;
use ovo_ai::auth::oauth::meta::{MetaEndpoints, meta_oauth_with_endpoints};
use ovo_ai::auth::oauth::openai_chatgpt::{ChatGptEndpoints, openai_chatgpt_oauth_with_endpoints};
use ovo_ai::auth::oauth::openai_codex::{CodexEndpoints, openai_codex_oauth_with_endpoints};
use ovo_ai::auth::oauth::openrouter::{OpenRouterEndpoints, openrouter_oauth_with_endpoints};
use ovo_ai::auth::oauth::radius::radius_oauth_with_port;
use ovo_ai::auth::oauth::trusted_http_url;
use ovo_ai::auth::oauth::xai::{XaiEndpoints, xai_oauth_with_endpoints};
use ovo_ai::auth::resolve::{AuthClock, OAuthAuth};
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, Credential, LoginOptions,
    OAuthCredential,
};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::{AuthType, CreateModelsOptions, create_models};
use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
use ovo_ai::provider::{
    ApiDispatch, BoxFuture, ModelType, Provider, ProviderAuth, ProviderSpec, create_provider,
};
use ovo_ai::providers::{builtin_models, github_copilot, openai};
use ovo_ai::types::model::{AnyModel, Model};
use secrecy::{ExposeSecret as _, SecretString};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn http() -> Arc<HttpClient> {
    Arc::new(HttpClient::new(HttpClientConfig::default()))
}

fn fixed_clock(ms: f64) -> AuthClock {
    Arc::new(move || ms)
}

fn tokio_clock(base_ms: f64) -> AuthClock {
    let start = tokio::time::Instant::now();
    Arc::new(move || {
        #[expect(clippy::cast_precision_loss, reason = "test elapsed ms fits f64")]
        let elapsed = start.elapsed().as_millis() as f64;
        base_ms + elapsed
    })
}

fn jwt_with_payload(payload: &Value) -> String {
    let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"none","typ":"JWT"}"#);
    let body = URL_SAFE_NO_PAD.encode(payload.to_string());
    format!("{header}.{body}.sig")
}

fn codex_jwt(account: &str) -> String {
    jwt_with_payload(&json!({
        "https://api.openai.com/auth": {
            "chatgpt_account_id": account
        }
    }))
}

type EventHook = Arc<dyn Fn(&AuthEvent) + Send + Sync>;

struct ScriptedInteraction {
    signal: CancellationToken,
    prompts: Mutex<VecDeque<Result<String, ModelsError>>>,
    events: Arc<Mutex<Vec<AuthEvent>>>,
    on_event: Option<EventHook>,
}

impl ScriptedInteraction {
    fn new(prompts: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            signal: CancellationToken::new(),
            prompts: Mutex::new(prompts.into_iter().map(|s| Ok(s.to_owned())).collect()),
            events: Arc::new(Mutex::new(Vec::new())),
            on_event: None,
        })
    }

    fn with_signal(signal: CancellationToken, prompts: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            signal,
            prompts: Mutex::new(prompts.into_iter().map(|s| Ok(s.to_owned())).collect()),
            events: Arc::new(Mutex::new(Vec::new())),
            on_event: None,
        })
    }

    fn with_event_hook(prompts: Vec<&str>, on_event: EventHook) -> Arc<Self> {
        Arc::new(Self {
            signal: CancellationToken::new(),
            prompts: Mutex::new(prompts.into_iter().map(|s| Ok(s.to_owned())).collect()),
            events: Arc::new(Mutex::new(Vec::new())),
            on_event: Some(on_event),
        })
    }
}

impl AuthInteraction for ScriptedInteraction {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }

    fn prompt(&self, prompt: AuthPrompt) -> BoxFuture<'_, Result<String, ModelsError>> {
        let next = self
            .prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        let signal = prompt.signal.unwrap_or_else(|| self.signal.clone());
        Box::pin(async move {
            if let Some(res) = next {
                res
            } else {
                signal.cancelled().await;
                Err(ModelsError::new(ModelsErrorCode::Auth, "prompt cancelled"))
            }
        })
    }

    fn notify(&self, event: AuthEvent) {
        if let Some(hook) = &self.on_event {
            hook(&event);
        }
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(event);
    }
}

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .unwrap_or_else(|e| panic!("bind free port: {e}"));
    listener
        .local_addr()
        .unwrap_or_else(|e| panic!("local_addr: {e}"))
        .port()
}

async fn send_raw_http(port: u16, raw: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap_or_else(|e| panic!("connect callback: {e}"));
    stream
        .write_all(raw.as_bytes())
        .await
        .unwrap_or_else(|e| panic!("write raw: {e}"));
    stream
        .flush()
        .await
        .unwrap_or_else(|e| panic!("flush raw: {e}"));
    let mut buf = Vec::new();
    stream
        .read_to_end(&mut buf)
        .await
        .unwrap_or_else(|e| panic!("read response: {e}"));
    String::from_utf8_lossy(&buf).into_owned()
}

fn register_oauth_provider(
    id: &str,
    oauth: OAuthAuth,
) -> (Arc<ovo_ai::models::Models>, Arc<InMemoryCredentialStore>) {
    let store = Arc::new(InMemoryCredentialStore::new());
    let mut opts = CreateModelsOptions::default();
    let credentials: Arc<dyn CredentialStore> = Arc::<InMemoryCredentialStore>::clone(&store);
    opts.credentials = Some(credentials);
    let models = create_models(opts);
    let model: Model = serde_json::from_value(json!({
        "id": "m1",
        "name": "M1",
        "api": "openai-responses",
        "provider": id,
        "baseUrl": "https://example.invalid",
        "input": ["text"],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "reasoning": false,
        "contextWindow": 1000,
        "maxTokens": 100
    }))
    .unwrap_or_else(|e| panic!("model: {e}"));
    let spec = ProviderSpec {
        id: id.to_owned(),
        name: Some(id.to_owned()),
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: None,
            oauth: Some(oauth),
        },
        models: vec![AnyModel::Chat(Box::new(model))],
        api: Some(ApiDispatch::Single(Arc::new(NoopChat))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    };
    models.set_provider(Arc::new(
        create_provider(spec).unwrap_or_else(|e| panic!("provider: {e}")),
    ));
    (models, store)
}

struct NoopChat;

impl ovo_ai::provider::ChatApi for NoopChat {
    fn stream(
        &self,
        model: &Model,
        _context: ovo_ai::transcript::TranscriptContext,
        _options: ovo_ai::options::StreamOptions,
    ) -> ovo_ai::stream::AssistantStream {
        ovo_ai::stream::AssistantStream::failed(
            ovo_ai::types::message::AssistantMessage::empty(model, 0),
            String::from("noop"),
        )
    }
}

struct SequenceResponder {
    responses: Mutex<VecDeque<ResponseTemplate>>,
}

impl SequenceResponder {
    fn new(responses: Vec<ResponseTemplate>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
        }
    }
}

impl Respond for SequenceResponder {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| ResponseTemplate::new(500))
    }
}

fn query_param(url: &str, name: &str) -> Option<String> {
    url::Url::parse(url)
        .ok()?
        .query_pairs()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.into_owned())
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_codex() {
    assert_callback_server_guards().await;
    assert_codex_manual_fallback().await;
    assert_codex_device_flow().await;
    assert_codex_device_cancel().await;
}

async fn assert_callback_server_guards() {
    let signal = CancellationToken::new();
    let server = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("OpenAI"),
        host: String::from("127.0.0.1"),
        port: 0,
        redirect_host: None,
        path: String::from("/auth/callback"),
        state: Some(String::from("expected-state")),
        require_client_id: false,
        timeout: Some(Duration::from_secs(10)),
        signal: signal.clone(),
        complete: Arc::new(|params: CallbackParams| Box::pin(async move { Ok(params.code) })),
    })
    .await
    .unwrap_or_else(|e| panic!("start callback server: {e}"));
    let port = url::Url::parse(server.redirect_uri())
        .unwrap_or_else(|e| panic!("redirect uri: {e}"))
        .port()
        .unwrap_or_else(|| panic!("missing port"));

    let post_resp = send_raw_http(
        port,
        "POST /auth/callback?state=expected-state&code=c1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    )
    .await;
    assert!(post_resp.starts_with("HTTP/1.1 405"), "{post_resp}");

    let not_found = send_raw_http(port, "GET /wrong HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").await;
    assert!(not_found.starts_with("HTTP/1.1 404"), "{not_found}");

    let bad_state = send_raw_http(
        port,
        "GET /auth/callback?state=wrong&code=c1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    )
    .await;
    assert!(bad_state.starts_with("HTTP/1.1 400"), "{bad_state}");

    let huge_header = "a".repeat(17 * 1024);
    let too_large = send_raw_http(
        port,
        &format!("GET /auth/callback HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: {huge_header}\r\n\r\n"),
    )
    .await;
    assert!(too_large.starts_with("HTTP/1.1 431"), "{too_large}");

    let ok_resp = send_raw_http(
        port,
        "GET /auth/callback?state=expected-state&code=good-code HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    )
    .await;
    assert!(ok_resp.starts_with("HTTP/1.1 200"), "{ok_resp}");

    let dup_resp = send_raw_http(
        port,
        "GET /auth/callback?state=expected-state&code=second HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    )
    .await;
    assert!(dup_resp.starts_with("HTTP/1.1 409"), "{dup_resp}");
    assert_eq!(
        server
            .wait()
            .await
            .unwrap_or_else(|e| panic!("wait: {e}"))
            .as_deref(),
        Some("good-code"),
        "callback server must return first valid code"
    );
    server.close().await;
}

async fn assert_codex_manual_fallback() {
    // Occupied port falls back to manual paste and completes token exchange.
    let mock = MockServer::start().await;
    let access_jwt = codex_jwt("acct-codex-1");
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": access_jwt,
            "refresh_token": "codex-refresh-1",
            "expires_in": 3600
        })))
        .mount(&mock)
        .await;
    let occupied = TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap_or_else(|e| panic!("occupy port: {e}"));
    let occupied_port = occupied
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"))
        .port();
    let endpoints = CodexEndpoints {
        authorize_url: format!("{}/oauth/authorize", mock.uri()),
        token_url: format!("{}/oauth/token", mock.uri()),
        device_user_code_url: format!("{}/device/usercode", mock.uri()),
        device_token_url: format!("{}/device/token", mock.uri()),
        device_verification_uri: format!("{}/device", mock.uri()),
        device_redirect_uri: format!("{}/deviceauth/callback", mock.uri()),
        callback_port: occupied_port,
        redirect_uri: format!("http://127.0.0.1:{occupied_port}/auth/callback"),
        callback_host: String::from("127.0.0.1"),
    };
    let captured_state = Arc::new(Mutex::new(String::new()));
    let state_sink = Arc::clone(&captured_state);
    let interaction = Arc::new(ManualStateInteraction {
        signal: CancellationToken::new(),
        state: state_sink,
        method: Mutex::new(Some(String::from("browser"))),
    });
    let (models, store) = register_oauth_provider(
        "openai-codex",
        openai_codex_oauth_with_endpoints(&http(), &fixed_clock(1_000_000.0), endpoints, None),
    );
    let saved = models
        .login(
            "openai-codex",
            AuthType::OAuth,
            interaction,
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("codex manual login: {e}"));
    drop(occupied);
    let Credential::OAuth(cred) = saved else {
        panic!("expected oauth credential");
    };
    assert_eq!(
        cred.extra.get("accountId").and_then(Value::as_str),
        Some("acct-codex-1"),
        "codex manual flow extracts accountId"
    );
    assert!(
        store
            .read("openai-codex")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_some(),
        "codex manual flow persists credential"
    );
}

async fn assert_codex_device_flow() {
    // Device flow handles pending -> complete -> code exchange with accountId.
    let device_mock = MockServer::start().await;
    let dev_jwt = codex_jwt("acct-codex-device");
    Mock::given(method("POST"))
        .and(path("/device/usercode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_auth_id": "dev-1",
            "user_code": "USER-1234",
            "interval": 1
        })))
        .mount(&device_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/device/token"))
        .respond_with(SequenceResponder::new(vec![
            ResponseTemplate::new(403)
                .set_body_json(json!({"error": "deviceauth_authorization_pending"})),
            ResponseTemplate::new(200).set_body_json(json!({
                "authorization_code": "dev-code-1",
                "code_verifier": "dev-verifier-1"
            })),
        ]))
        .mount(&device_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": dev_jwt,
            "refresh_token": "codex-dev-refresh-1",
            "expires_in": 3600
        })))
        .mount(&device_mock)
        .await;
    let dev_endpoints = CodexEndpoints {
        authorize_url: format!("{}/oauth/authorize", device_mock.uri()),
        token_url: format!("{}/oauth/token", device_mock.uri()),
        device_user_code_url: format!("{}/device/usercode", device_mock.uri()),
        device_token_url: format!("{}/device/token", device_mock.uri()),
        device_verification_uri: format!("{}/device", device_mock.uri()),
        device_redirect_uri: format!("{}/deviceauth/callback", device_mock.uri()),
        callback_port: 0,
        redirect_uri: String::from("http://127.0.0.1:0/auth/callback"),
        callback_host: String::from("127.0.0.1"),
    };
    let (dev_models, dev_store) = register_oauth_provider(
        "openai-codex",
        openai_codex_oauth_with_endpoints(&http(), &tokio_clock(2_000_000.0), dev_endpoints, None),
    );
    let dev_saved = dev_models
        .login(
            "openai-codex",
            AuthType::OAuth,
            ScriptedInteraction::new(vec!["device_code"]),
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("device flow login succeeds: {e}"));
    let Credential::OAuth(dev_cred) = dev_saved else {
        panic!("expected oauth credential");
    };
    assert_eq!(
        dev_cred.extra.get("accountId").and_then(Value::as_str),
        Some("acct-codex-device"),
        "codex device flow extracts accountId"
    );
    assert!(
        dev_store
            .read("openai-codex")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_some(),
        "codex device flow persists credential"
    );
}

async fn assert_codex_device_cancel() {
    // Device flow cancellation commits zero writes.
    let cancel_signal = CancellationToken::new();
    let trigger = cancel_signal.clone();
    let cancel_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/device/usercode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_auth_id": "dev-2",
            "user_code": "USER-9999",
            "interval": 5
        })))
        .mount(&cancel_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/device/token"))
        .respond_with(move |_req: &Request| {
            trigger.cancel();
            ResponseTemplate::new(403)
                .set_body_json(json!({"error": "deviceauth_authorization_pending"}))
        })
        .mount(&cancel_mock)
        .await;
    let cancel_endpoints = CodexEndpoints {
        authorize_url: format!("{}/oauth/authorize", cancel_mock.uri()),
        token_url: format!("{}/oauth/token", cancel_mock.uri()),
        device_user_code_url: format!("{}/device/usercode", cancel_mock.uri()),
        device_token_url: format!("{}/device/token", cancel_mock.uri()),
        device_verification_uri: format!("{}/device", cancel_mock.uri()),
        device_redirect_uri: format!("{}/deviceauth/callback", cancel_mock.uri()),
        callback_port: 0,
        redirect_uri: String::from("http://127.0.0.1:0/auth/callback"),
        callback_host: String::from("127.0.0.1"),
    };
    let (cancel_models, cancel_store) = register_oauth_provider(
        "openai-codex",
        openai_codex_oauth_with_endpoints(
            &http(),
            &fixed_clock(2_000_000.0),
            cancel_endpoints,
            None,
        ),
    );
    assert!(
        cancel_models
            .login(
                "openai-codex",
                AuthType::OAuth,
                ScriptedInteraction::with_signal(cancel_signal, vec!["device_code"]),
                LoginOptions::default(),
            )
            .await
            .is_err(),
        "cancelled device flow must fail"
    );
    assert!(
        cancel_store
            .read("openai-codex")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_none(),
        "cancelled device flow must commit zero writes"
    );
}

struct ManualStateInteraction {
    signal: CancellationToken,
    state: Arc<Mutex<String>>,
    method: Mutex<Option<String>>,
}

impl AuthInteraction for ManualStateInteraction {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }

    fn prompt(&self, prompt: AuthPrompt) -> BoxFuture<'_, Result<String, ModelsError>> {
        match prompt.kind {
            AuthPromptKind::Select { .. } => {
                let method = self
                    .method
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .unwrap_or_default();
                Box::pin(async move { Ok(method) })
            }
            AuthPromptKind::ManualCode { .. } => {
                let state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                Box::pin(async move { Ok(format!("manual-code#{state}")) })
            }
            _ => Box::pin(async { Err(ModelsError::new(ModelsErrorCode::Auth, "unexpected")) }),
        }
    }

    fn notify(&self, event: AuthEvent) {
        if let AuthEvent::AuthUrl { url, .. } = event
            && let Some(state) = query_param(&url, "state")
        {
            *self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
        }
    }
}

#[tokio::test]
async fn oauth_chatgpt_openrouter() {
    assert_chatgpt_and_classifier_filter().await;
    assert_openrouter_flow().await;
}

fn chatgpt_callback_interaction(port: u16) -> Arc<ScriptedInteraction> {
    let redirect = format!("http://127.0.0.1:{port}/auth/callback");
    ScriptedInteraction::with_event_hook(
        vec![],
        Arc::new(move |event| {
            if let AuthEvent::AuthUrl { url, .. } = event {
                let state = query_param(url, "state").unwrap_or_else(|| panic!("missing state"));
                let redirect = redirect.clone();
                tokio::spawn(async move {
                    let target =
                        format!("{redirect}?code=gpt-code&state={state}&client_id=issued-123");
                    drop(reqwest::get(target).await);
                });
            }
        }),
    )
}

fn chatgpt_valid_login_options() -> LoginOptions {
    let mut opts = LoginOptions::default();
    opts.get_device_id = Some(Arc::new(|| {
        Ok(String::from("550E8400-E29B-41D4-A716-446655440000"))
    }));
    opts
}

async fn assert_chatgpt_rejects_missing_direct_scope(
    models: &Arc<ovo_ai::models::Models>,
    store: &Arc<InMemoryCredentialStore>,
    port: u16,
) {
    let seeded = Credential::OAuth(OAuthCredential {
        access: SecretString::from(String::from("seeded-access")),
        refresh: SecretString::from(String::from("seeded-refresh")),
        expires: 999_999.0,
        extra: serde_json::Map::new(),
        key_order: Vec::new(),
    });
    let seed_copy = seeded.clone();
    store
        .modify(
            "openai",
            Box::new(move |_| Box::pin(async move { Ok(Some(seed_copy)) })),
        )
        .await
        .unwrap_or_else(|e| panic!("seed openai: {e}"));
    for case in ["missing scope", "missing direct scope"] {
        let Err(err) = models
            .login(
                "openai",
                AuthType::OAuth,
                chatgpt_callback_interaction(port),
                chatgpt_valid_login_options(),
            )
            .await
        else {
            panic!("chatgpt login with {case} must fail");
        };
        assert_eq!(err.code, ModelsErrorCode::Oauth, "error code for {case}");
        assert_eq!(
            store
                .read("openai")
                .await
                .unwrap_or_else(|e| panic!("read: {e}")),
            Some(seeded.clone()),
            "chatgpt login with {case} must preserve seeded credential"
        );
    }
}

async fn start_chatgpt_token_mock(direct_scope: &str) -> MockServer {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(SequenceResponder::new(vec![
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "chatgpt-bad-no-scope",
                "refresh_token": "chatgpt-bad-refresh",
                "expires_in": 3600,
                "id_token": "header.payload.sig"
            })),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "chatgpt-bad-missing-direct",
                "refresh_token": "chatgpt-bad-refresh",
                "expires_in": 3600,
                "id_token": "header.payload.sig",
                "scope": "openid profile email"
            })),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "chatgpt-access",
                "refresh_token": "chatgpt-refresh",
                "expires_in": 3600,
                "id_token": "header.payload.sig",
                "scope": direct_scope
            })),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "chatgpt-access-2",
                "refresh_token": "chatgpt-refresh-2",
                "expires_in": 3600,
                "scope": direct_scope
            })),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "chatgpt-access-bad-refresh",
                "refresh_token": "chatgpt-refresh-bad-refresh",
                "expires_in": 3600,
                "scope": "openid profile email"
            })),
        ]))
        .mount(&mock)
        .await;
    mock
}

async fn assert_chatgpt_and_classifier_filter() {
    let direct_scope =
        "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
    let expected_scopes = json!([
        "openid",
        "profile",
        "email",
        "offline_access",
        "resource.invoke",
        "chatgpt.tokens.use.direct"
    ]);
    let mock = start_chatgpt_token_mock(direct_scope).await;

    let port = free_port();
    let endpoints = ChatGptEndpoints {
        authorize_url: format!("{}/authorize", mock.uri()),
        token_url: format!("{}/token", mock.uri()),
        callback_port: port,
        callback_host: String::from("127.0.0.1"),
        redirect_uri: format!("http://127.0.0.1:{port}/auth/callback"),
    };
    let oauth =
        openai_chatgpt_oauth_with_endpoints(&http(), &fixed_clock(10_000.0), endpoints, None);
    let (models, store) = register_oauth_provider("openai", oauth.clone());

    // Missing or invalid device UUID fails with zero writes.
    let mut bad_opts = LoginOptions::default();
    bad_opts.get_device_id = Some(Arc::new(|| Ok(String::from("not-a-uuid"))));
    assert!(
        models
            .login(
                "openai",
                AuthType::OAuth,
                ScriptedInteraction::new(vec![]),
                bad_opts
            )
            .await
            .is_err(),
        "invalid device UUID must fail"
    );
    assert!(
        store
            .read("openai")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_none(),
        "failed chatgpt login must commit zero writes"
    );

    assert_chatgpt_rejects_missing_direct_scope(&models, &store, port).await;

    let saved = models
        .login(
            "openai",
            AuthType::OAuth,
            chatgpt_callback_interaction(port),
            chatgpt_valid_login_options(),
        )
        .await
        .unwrap_or_else(|e| panic!("chatgpt login: {e}"));
    let Credential::OAuth(cred) = saved else {
        panic!("expected oauth");
    };
    assert_eq!(
        cred.extra.get("clientId").and_then(Value::as_str),
        Some("issued-123"),
        "chatgpt stores issued clientId"
    );
    assert_eq!(
        cred.extra.get("scopes"),
        Some(&expected_scopes),
        "chatgpt login stores parsed scopes"
    );
    let refreshed = (oauth.refresh)(cred, CancellationToken::new())
        .await
        .unwrap_or_else(|e| panic!("chatgpt refresh: {e}"));
    assert_eq!(
        refreshed.access.expose_secret(),
        "chatgpt-access-2",
        "chatgpt refresh updates access token"
    );
    assert_eq!(
        refreshed.extra.get("clientId").and_then(Value::as_str),
        Some("issued-123"),
        "chatgpt refresh preserves clientId"
    );
    assert_eq!(
        refreshed.extra.get("scopes"),
        Some(&expected_scopes),
        "chatgpt refresh preserves parsed scopes"
    );
    let Err(refresh_err) = (oauth.refresh)(refreshed.clone(), CancellationToken::new()).await
    else {
        panic!("chatgpt refresh without direct scope must fail");
    };
    assert_eq!(
        refresh_err.code,
        ModelsErrorCode::Oauth,
        "chatgpt refresh scope failure code"
    );

    assert_openai_classifier_filter(refreshed);
}

fn assert_openai_classifier_filter(refreshed: OAuthCredential) {
    // OpenAI provider filters classifiers only for OAuth credentials.
    let openai_provider = openai(&http()).unwrap_or_else(|e| panic!("openai provider: {e}"));
    let classifier: AnyModel = serde_json::from_value(json!({
        "type": "classifier",
        "id": "cls-1",
        "name": "Classifier",
        "api": "openai-decisions",
        "provider": "openai",
        "baseUrl": "https://api.openai.com/v1",
        "input": [],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 1000
    }))
    .unwrap_or_else(|e| panic!("classifier: {e}"));
    let all = vec![classifier];
    assert_eq!(
        openai_provider.filter_all_models(&all, None).len(),
        1,
        "non-oauth keeps classifiers"
    );
    assert_eq!(
        openai_provider
            .filter_all_models(&all, Some(&Credential::OAuth(refreshed)))
            .len(),
        0,
        "oauth hides classifiers"
    );
}

async fn assert_openrouter_flow() {
    // OpenRouter random-path ephemeral callback and no-op refresh.
    let or_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/keys"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "key": "sk-or-permanent" })))
        .mount(&or_mock)
        .await;
    let or_oauth = openrouter_oauth_with_endpoints(
        &http(),
        OpenRouterEndpoints {
            authorize_url: format!("{}/auth", or_mock.uri()),
            token_url: format!("{}/keys", or_mock.uri()),
            callback_host: String::from("127.0.0.1"),
        },
        None,
    );
    let (or_models, _) = register_oauth_provider("openrouter", or_oauth.clone());
    let or_interaction = ScriptedInteraction::with_event_hook(
        vec![],
        Arc::new(|event| {
            if let AuthEvent::AuthUrl { url, .. } = event {
                let callback_url =
                    query_param(url, "callback_url").unwrap_or_else(|| panic!("callback_url"));
                tokio::spawn(async move {
                    drop(reqwest::get(format!("{callback_url}?code=or-code")).await);
                });
            }
        }),
    );
    let or_saved = or_models
        .login(
            "openrouter",
            AuthType::OAuth,
            or_interaction,
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("openrouter login: {e}"));
    let Credential::OAuth(or_cred) = or_saved else {
        panic!("expected oauth");
    };
    assert_eq!(
        or_cred.access.expose_secret(),
        "sk-or-permanent",
        "openrouter returns exchanged key"
    );
    assert_eq!(
        or_cred.refresh.expose_secret(),
        "",
        "openrouter has empty refresh token"
    );
    assert_eq!(
        (or_oauth.refresh)(or_cred.clone(), CancellationToken::new())
            .await
            .unwrap_or_else(|e| panic!("noop refresh: {e}")),
        or_cred,
        "openrouter refresh is a no-op"
    );
}

struct DeferredPromptInteraction {
    signal: CancellationToken,
    release_prompt: Arc<tokio::sync::Notify>,
    prompt_result: String,
    on_event: EventHook,
}

impl AuthInteraction for DeferredPromptInteraction {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }
    fn prompt(&self, _prompt: AuthPrompt) -> BoxFuture<'_, Result<String, ModelsError>> {
        let release = Arc::clone(&self.release_prompt);
        let result = self.prompt_result.clone();
        Box::pin(async move {
            release.notified().await;
            Ok(result)
        })
    }
    fn notify(&self, event: AuthEvent) {
        (self.on_event)(&event);
    }
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_claimed_callback_survives_empty_manual_prompt() {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap_or_else(|e| panic!("bind token server: {e}"));
    let token_port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("token addr: {e}"))
        .port();
    let exchange_started = Arc::new(tokio::sync::Notify::new());
    let exchange_release = Arc::new(tokio::sync::Notify::new());
    let started_tx = Arc::clone(&exchange_started);
    let release_rx = Arc::clone(&exchange_release);
    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener
            .accept()
            .await
            .unwrap_or_else(|e| panic!("accept token: {e}"));
        let mut buf = [0_u8; 4096];
        drop(stream.read(&mut buf).await);
        started_tx.notify_one();
        release_rx.notified().await;
        let body = r#"{"key":"sk-or-claimed"}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        drop(stream.write_all(resp.as_bytes()).await);
        drop(stream.flush().await);
    });

    let or_oauth = openrouter_oauth_with_endpoints(
        &http(),
        OpenRouterEndpoints {
            authorize_url: format!("http://127.0.0.1:{token_port}/auth"),
            token_url: format!("http://127.0.0.1:{token_port}/keys"),
            callback_host: String::from("127.0.0.1"),
        },
        None,
    );
    let (or_models, _) = register_oauth_provider("openrouter", or_oauth);
    let release_prompt = Arc::new(tokio::sync::Notify::new());
    let browser_task = Arc::new(Mutex::new(None::<tokio::task::JoinHandle<u16>>));
    let task_sink = Arc::clone(&browser_task);
    let interaction = Arc::new(DeferredPromptInteraction {
        signal: CancellationToken::new(),
        release_prompt: Arc::clone(&release_prompt),
        prompt_result: String::new(),
        on_event: Arc::new(move |event| {
            if let AuthEvent::AuthUrl { url, .. } = event {
                let callback_url =
                    query_param(url, "callback_url").unwrap_or_else(|| panic!("callback_url"));
                let handle = tokio::spawn(async move {
                    let resp = reqwest::get(format!("{callback_url}?code=claimed-code"))
                        .await
                        .unwrap_or_else(|e| panic!("browser callback request: {e}"));
                    resp.status().as_u16()
                });
                *task_sink
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(handle);
            }
        }),
    });
    let login_task = tokio::spawn(async move {
        or_models
            .login(
                "openrouter",
                AuthType::OAuth,
                interaction,
                LoginOptions::default(),
            )
            .await
    });
    exchange_started.notified().await;
    release_prompt.notify_one();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    exchange_release.notify_one();
    let saved = login_task
        .await
        .unwrap_or_else(|e| panic!("join: {e}"))
        .unwrap_or_else(|e| panic!("claimed callback must win over empty manual input: {e}"));
    drop(server_task);
    let Credential::OAuth(cred) = saved else {
        panic!("expected oauth");
    };
    assert_eq!(
        cred.access.expose_secret(),
        "sk-or-claimed",
        "claimed callback key must be returned"
    );
    let browser_handle = browser_task
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
        .unwrap_or_else(|| panic!("browser callback task was never spawned"));
    let status = browser_handle
        .await
        .unwrap_or_else(|e| panic!("browser callback join: {e}"));
    assert_eq!(status, 200, "browser callback must receive 200 OK");
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_callback_cancel_rejects_late_callback() {
    let calls = Arc::new(AtomicUsize::new(0));
    let call_counter = Arc::clone(&calls);
    let server = CallbackServer::start(CallbackServerOptions {
        provider_name: String::from("OpenRouter"),
        host: String::from("127.0.0.1"),
        port: 0,
        redirect_host: None,
        path: String::from("/oauth/callback"),
        state: None,
        require_client_id: false,
        timeout: Some(Duration::from_secs(10)),
        signal: CancellationToken::new(),
        complete: Arc::new(move |params: CallbackParams| {
            call_counter.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { Ok(params.code) })
        }),
    })
    .await
    .unwrap_or_else(|e| panic!("start callback server: {e}"));
    let port = url::Url::parse(server.redirect_uri())
        .unwrap_or_else(|e| panic!("url: {e}"))
        .port()
        .unwrap_or_else(|| panic!("port"));
    server.cancel().await;
    let late = send_raw_http(
        port,
        "GET /oauth/callback?code=late HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    )
    .await;
    assert!(
        late.starts_with("HTTP/1.1 409"),
        "late callback after cancel must return 409: {late}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "cancelled callback must never invoke complete"
    );
    server.close().await;
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_builtin_callback_host_env() {
    if TcpListener::bind(("::1", 0)).await.is_ok() {
        let mut opts = CreateModelsOptions::default();
        opts.env = Some(Arc::new(MapEnv::new([(
            String::from("PI_OAUTH_CALLBACK_HOST"),
            String::from("::1"),
        )])));
        let models = builtin_models(opts, &http()).unwrap_or_else(|e| panic!("builtins: {e}"));
        let signal = CancellationToken::new();
        let cancel = signal.clone();
        let captured = Arc::new(Mutex::new(None::<String>));
        let sink = Arc::clone(&captured);
        let interaction = Arc::new(DeferredPromptWithMethod {
            signal,
            method: String::new(),
            on_event: Arc::new(move |event| {
                if let AuthEvent::AuthUrl { url, .. } = event {
                    *sink
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        query_param(url, "callback_url");
                    cancel.cancel();
                }
            }),
        });
        drop(
            models
                .login(
                    "openrouter",
                    AuthType::OAuth,
                    interaction,
                    LoginOptions::default(),
                )
                .await,
        );
        let callback_url = captured
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert!(
            callback_url
                .as_deref()
                .is_some_and(|u| u.starts_with("http://[::1]:")),
            "openrouter must bind PI_OAUTH_CALLBACK_HOST=::1, got {callback_url:?}"
        );
    }

    let unbindable_env = || -> Option<Arc<dyn ovo_ai::auth::env::Env>> {
        Some(Arc::new(MapEnv::new([(
            String::from("PI_OAUTH_CALLBACK_HOST"),
            String::from("203.0.113.1"),
        )])))
    };
    let mut opts = CreateModelsOptions::default();
    opts.env = unbindable_env();
    let models = builtin_models(opts, &http()).unwrap_or_else(|e| panic!("builtins: {e}"));

    // OpenRouter must fail binding 203.0.113.1.
    let Err(or_err) = models
        .login(
            "openrouter",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![]),
            LoginOptions::default(),
        )
        .await
    else {
        panic!("openrouter must fail to bind unbindable PI_OAUTH_CALLBACK_HOST");
    };
    assert!(
        or_err
            .to_string()
            .contains("Failed to start OpenRouter callback server"),
        "unexpected openrouter error: {or_err}"
    );

    // OpenAI ChatGPT must fail binding 203.0.113.1 (not report port in use).
    let mut chatgpt_opts = LoginOptions::default();
    chatgpt_opts.get_device_id = Some(Arc::new(|| {
        Ok(String::from("550E8400-E29B-41D4-A716-446655440000"))
    }));
    let Err(gpt_err) = models
        .login(
            "openai",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![]),
            chatgpt_opts,
        )
        .await
    else {
        panic!("openai must fail to bind unbindable PI_OAUTH_CALLBACK_HOST");
    };
    assert!(
        gpt_err
            .to_string()
            .contains("Failed to start ChatGPT callback server"),
        "unexpected openai error: {gpt_err}"
    );

    assert_anthropic_and_codex_unbindable_host(&models).await;
}

async fn assert_anthropic_and_codex_unbindable_host(models: &Arc<ovo_ai::models::Models>) {
    // Anthropic must fail binding 203.0.113.1 on both 53692 and ephemeral port 0.
    let ant_signal = CancellationToken::new();
    let ant_cancel = ant_signal.clone();
    let ant_url = Arc::new(Mutex::new(None::<String>));
    let ant_sink = Arc::clone(&ant_url);
    let ant_interaction = Arc::new(DeferredPromptWithMethod {
        signal: ant_signal,
        method: String::from("browser"),
        on_event: Arc::new(move |event| {
            if let AuthEvent::AuthUrl { url, .. } = event {
                *ant_sink
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    query_param(url, "redirect_uri");
                ant_cancel.cancel();
            }
        }),
    });
    drop(
        models
            .login(
                "anthropic",
                AuthType::OAuth,
                ant_interaction,
                LoginOptions::default(),
            )
            .await,
    );
    assert_eq!(
        ant_url
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref(),
        Some("http://localhost:53692/callback"),
        "anthropic must fall back to default redirect_uri when PI_OAUTH_CALLBACK_HOST cannot bind"
    );

    // Codex must not bind 127.0.0.1:1455 when PI_OAUTH_CALLBACK_HOST is unbindable.
    if TcpListener::bind(("127.0.0.1", 1455)).await.is_ok() {
        let codex_signal = CancellationToken::new();
        let codex_cancel = codex_signal.clone();
        let url_seen = Arc::new(tokio::sync::Notify::new());
        let seen_tx = Arc::clone(&url_seen);
        let codex_interaction = Arc::new(DeferredPromptWithMethod {
            signal: codex_signal,
            method: String::from("browser"),
            on_event: Arc::new(move |event| {
                if matches!(event, AuthEvent::AuthUrl { .. }) {
                    seen_tx.notify_one();
                }
            }),
        });
        let login_task = tokio::spawn({
            let models = Arc::clone(models);
            async move {
                models
                    .login(
                        "openai-codex",
                        AuthType::OAuth,
                        codex_interaction,
                        LoginOptions::default(),
                    )
                    .await
            }
        });
        url_seen.notified().await;
        let bound_v4 = TcpListener::bind(("127.0.0.1", 1455)).await;
        codex_cancel.cancel();
        drop(login_task.await);
        assert!(
            bound_v4.is_ok(),
            "openai-codex must not bind 127.0.0.1:1455 when PI_OAUTH_CALLBACK_HOST is unbindable"
        );
    }
}

struct DeferredPromptWithMethod {
    signal: CancellationToken,
    method: String,
    on_event: EventHook,
}

impl AuthInteraction for DeferredPromptWithMethod {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }
    fn prompt(&self, prompt: AuthPrompt) -> BoxFuture<'_, Result<String, ModelsError>> {
        if let AuthPromptKind::Select { .. } = prompt.kind {
            let method = self.method.clone();
            Box::pin(async move { Ok(method) })
        } else {
            let sig = prompt.signal.unwrap_or_else(|| self.signal.clone());
            Box::pin(async move {
                sig.cancelled().await;
                Err(ModelsError::new(ModelsErrorCode::Auth, "cancelled"))
            })
        }
    }
    fn notify(&self, event: AuthEvent) {
        (self.on_event)(&event);
    }
}

#[tokio::test]
async fn oauth_anthropic_radius() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "ant-access",
            "refresh_token": "ant-refresh",
            "expires_in": 3600
        })))
        .mount(&mock)
        .await;
    let endpoints = AnthropicEndpoints {
        authorize_url: format!("{}/authorize", mock.uri()),
        token_url: format!("{}/token", mock.uri()),
        callback_port: 0,
        callback_host: String::from("127.0.0.1"),
        copy_code_redirect_uri: format!("{}/copy", mock.uri()),
    };
    let ant_oauth = anthropic_oauth_with_endpoints(&http(), &fixed_clock(1_000.0), endpoints, None);
    let (ant_models, _) = register_oauth_provider("anthropic", ant_oauth.clone());
    let state_holder = Arc::new(Mutex::new(String::new()));
    let ant_interaction = Arc::new(ManualStateInteraction {
        signal: CancellationToken::new(),
        state: state_holder,
        method: Mutex::new(Some(String::from("copy_code"))),
    });
    let saved = ant_models
        .login(
            "anthropic",
            AuthType::OAuth,
            ant_interaction,
            LoginOptions::default(),
        )
        .await
        .expect("anthropic copy_code");
    let Credential::OAuth(cred) = saved else {
        panic!("expected oauth");
    };
    assert_eq!(cred.access.expose_secret(), "ant-access");
    assert!(
        (ant_oauth.refresh)(cred, CancellationToken::new())
            .await
            .is_ok()
    );

    // Radius rejects untrusted discovery URL.
    assert!(trusted_http_url("file:///etc/passwd").is_none());
    assert!(trusted_http_url("javascript:alert(1)").is_none());
    let radius_mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/oauth"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "authorizationEndpoint": "file:///etc/passwd"
        })))
        .mount(&radius_mock)
        .await;
    let bad_radius = radius_oauth_with_port(
        &http(),
        &fixed_clock(1_000.0),
        "Radius",
        &radius_mock.uri(),
        0,
    );
    let (r_models, r_store) = register_oauth_provider("radius", bad_radius);
    assert!(
        r_models
            .login(
                "radius",
                AuthType::OAuth,
                ScriptedInteraction::new(vec!["browser"]),
                LoginOptions::default()
            )
            .await
            .is_err()
    );
    assert!(r_store.read("radius").await.expect("read").is_none());

    // Radius device code flow succeeds.
    Mock::given(method("POST"))
        .and(path("/v1/oauth/device"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "r-dev",
            "user_code": "RAD-1",
            "verification_uri": format!("{}/verify", radius_mock.uri()),
            "expires_in": 60,
            "interval": 1
        })))
        .mount(&radius_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "rad-access",
            "refresh_token": "rad-refresh",
            "expires_in": 3600,
            "scope": "gateway offline_access"
        })))
        .mount(&radius_mock)
        .await;
    let r_saved = r_models
        .login(
            "radius",
            AuthType::OAuth,
            ScriptedInteraction::new(vec!["device-code"]),
            LoginOptions::default(),
        )
        .await
        .expect("radius device login");
    let Credential::OAuth(r_cred) = r_saved else {
        panic!("expected oauth");
    };
    assert_eq!(
        r_cred.extra.get("scope").and_then(Value::as_str),
        Some("gateway offline_access")
    );
}

#[tokio::test]
async fn oauth_copilot() {
    let mock = MockServer::start().await;
    let policy_calls = Arc::new(AtomicUsize::new(0));
    let policy_counter = Arc::clone(&policy_calls);
    Mock::given(method("POST"))
        .and(path("/login/device/code"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "gh-dev",
            "user_code": "GH-1",
            "verification_uri": "https://github.com/login/device",
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/login/oauth/access_token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "ghu_token"
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/copilot_internal/v2/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "token": "tid=1;proxy-ep=proxy.enterprise.example;",
            "expires_at": 1_800_000_000
        })))
        .mount(&mock)
        .await;
    let known_id = ovo_ai::catalog::models("github-copilot", ModelType::Chat)
        .expect("copilot catalog")
        .into_iter()
        .next()
        .map(|m| ovo_ai::provider::model_ids(&m).1.to_owned())
        .expect("at least one copilot model");
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "picker-model",
                    "model_picker_enabled": true,
                    "policy": { "state": "enabled" }
                },
                {
                    "id": known_id,
                    "model_picker_enabled": true,
                    "policy": { "state": "unconfigured" }
                },
                {
                    "id": "disabled-model",
                    "model_picker_enabled": true,
                    "policy": { "state": "disabled" }
                },
                {
                    "id": "decision-1",
                    "capabilities": { "type": "decisions" },
                    "policy": { "state": "enabled" }
                }
            ]
        })))
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/models/{known_id}/policy")))
        .respond_with(move |_req: &Request| {
            policy_counter.fetch_add(1, Ordering::SeqCst);
            ResponseTemplate::new(500)
        })
        .mount(&mock)
        .await;

    let endpoints = CopilotEndpoints {
        device_code_url: Some(format!("{}/login/device/code", mock.uri())),
        access_token_url: Some(format!("{}/login/oauth/access_token", mock.uri())),
        copilot_token_url: Some(format!("{}/copilot_internal/v2/token", mock.uri())),
        api_base_url: Some(mock.uri()),
    };
    let oauth = github_copilot_oauth_with_endpoints(&http(), &fixed_clock(1_000.0), endpoints);
    let (models, _) = register_oauth_provider("github-copilot", oauth.clone());
    let saved = models
        .login(
            "github-copilot",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![""]),
            LoginOptions::default(),
        )
        .await
        .expect("copilot login");
    let Credential::OAuth(cred) = saved else {
        panic!("expected oauth");
    };
    assert_eq!(policy_calls.load(Ordering::SeqCst), 1);
    let available = cred
        .extra
        .get("availableModelIds")
        .and_then(Value::as_array)
        .expect("availableModelIds");
    assert!(available.iter().any(|v| v == "picker-model"));
    assert!(
        !available.iter().any(|v| v == "disabled-model"),
        "disabled policy model must be excluded"
    );
    let auth = (oauth.to_auth)(&cred).await.expect("to_auth");
    assert_eq!(
        auth.base_url.as_deref(),
        Some("https://api.enterprise.example")
    );
    assert_eq!(
        github_copilot_base_url(None, Some("corp.ghe.com")),
        "https://copilot-api.corp.ghe.com"
    );
    let provider = github_copilot(&http()).expect("copilot provider");
    let filtered = provider.filter_models(&provider.get_models(), Some(&Credential::OAuth(cred)));
    assert!(
        filtered
            .iter()
            .all(|m| m.id != "disabled-model" && m.id != "picker-model"),
        "filtered models must honor availableModelIds"
    );

    assert_copilot_cancel_during_policy(&known_id).await;
}

async fn assert_copilot_cancel_during_policy(known_id: &str) {
    // Cancelling during policy enable commits zero writes to the store.
    let cancel_mock = MockServer::start().await;
    let cancel_signal = CancellationToken::new();
    let cancel_trigger = cancel_signal.clone();
    Mock::given(method("POST"))
        .and(path("/login/device/code"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "gh-cancel",
            "user_code": "GH-2",
            "verification_uri": "https://github.com/login/device",
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&cancel_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/login/oauth/access_token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "ghu_cancel"
        })))
        .mount(&cancel_mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/copilot_internal/v2/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "token": "tid=2;proxy-ep=proxy.cancel.example;",
            "expires_at": 1_800_000_000
        })))
        .mount(&cancel_mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{
                "id": known_id,
                "model_picker_enabled": true,
                "policy": { "state": "unconfigured" }
            }]
        })))
        .mount(&cancel_mock)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/models/{known_id}/policy")))
        .respond_with(move |_req: &Request| {
            cancel_trigger.cancel();
            ResponseTemplate::new(200).set_body_json(json!({"state": "enabled"}))
        })
        .mount(&cancel_mock)
        .await;
    let cancel_endpoints = CopilotEndpoints {
        device_code_url: Some(format!("{}/login/device/code", cancel_mock.uri())),
        access_token_url: Some(format!("{}/login/oauth/access_token", cancel_mock.uri())),
        copilot_token_url: Some(format!("{}/copilot_internal/v2/token", cancel_mock.uri())),
        api_base_url: Some(cancel_mock.uri()),
    };
    let (cancel_models, cancel_store) = register_oauth_provider(
        "github-copilot",
        github_copilot_oauth_with_endpoints(&http(), &fixed_clock(1_000.0), cancel_endpoints),
    );
    let Err(cancel_err) = cancel_models
        .login(
            "github-copilot",
            AuthType::OAuth,
            ScriptedInteraction::with_signal(cancel_signal, vec![""]),
            LoginOptions::default(),
        )
        .await
    else {
        panic!("cancel during policy enable must fail");
    };
    assert_eq!(cancel_err.code, ModelsErrorCode::Auth, "cancel error code");
    assert!(
        cancel_store
            .read("github-copilot")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_none(),
        "cancelled Copilot login must commit zero writes"
    );
}

#[tokio::test]
async fn oauth_device_providers() {
    assert_kimi_device_flow().await;
    assert_meta_flow().await;
    assert_xai_flow().await;
}

async fn assert_kimi_device_flow() {
    // Kimi Code
    let kimi_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/oauth/device_authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "k-dev",
            "user_code": "K-1",
            "verification_uri": format!("{}/verify", kimi_mock.uri()),
            "verification_uri_complete": format!("{}/verify?c=K-1", kimi_mock.uri()),
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&kimi_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/oauth/token"))
        .respond_with(SequenceResponder::new(vec![
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "kimi-access-1",
                "refresh_token": "kimi-refresh-1",
                "expires_in": 3600
            })),
            ResponseTemplate::new(500),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "kimi-access-2",
                "refresh_token": "kimi-refresh-2",
                "expires_in": 3600
            })),
            ResponseTemplate::new(401).set_body_json(json!({"error": "invalid_grant"})),
        ]))
        .mount(&kimi_mock)
        .await;
    let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::new([(
        String::from("KIMI_CODE_OAUTH_HOST"),
        kimi_mock.uri(),
    )]));
    let kimi_oauth = kimi_coding_oauth(&http(), &env, &fixed_clock(1_000.0));
    let (k_models, _) = register_oauth_provider("kimi-coding", kimi_oauth.clone());
    let Credential::OAuth(k_cred) = k_models
        .login(
            "kimi-coding",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![]),
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("kimi login: {e}"))
    else {
        panic!("expected oauth");
    };
    let auth = (kimi_oauth.to_auth)(&k_cred)
        .await
        .unwrap_or_else(|e| panic!("kimi to_auth: {e}"));
    assert_eq!(
        auth.headers.and_then(|h| h
            .get("Authorization")
            .and_then(Value::as_str)
            .map(str::to_owned)),
        Some(String::from("Bearer kimi-access-1")),
        "kimi auth header mismatch"
    );
    let refreshed = (kimi_oauth.refresh)(k_cred, CancellationToken::new())
        .await
        .unwrap_or_else(|e| panic!("kimi refresh retries 500: {e}"));
    assert_eq!(
        refreshed.access.expose_secret(),
        "kimi-access-2",
        "kimi refresh access token mismatch"
    );
    assert!(
        (kimi_oauth.refresh)(refreshed, CancellationToken::new())
            .await
            .is_err(),
        "kimi 401 refresh must fail"
    );
}

async fn assert_meta_flow() {
    // Meta
    let meta_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/device"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "m-dev",
            "user_code": "M-1",
            "verification_uri": format!("{}/verify", meta_mock.uri()),
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&meta_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "meta-id-token"
        })))
        .mount(&meta_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/mint"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "api_key": "meta-api-key"
        })))
        .mount(&meta_mock)
        .await;
    let meta_oauth = meta_oauth_with_endpoints(
        &http(),
        &fixed_clock(1_000.0),
        MetaEndpoints {
            device_authorization_url: format!("{}/device", meta_mock.uri()),
            device_token_url: format!("{}/token", meta_mock.uri()),
            api_key_mint_url: format!("{}/mint", meta_mock.uri()),
        },
    );
    let (m_models, _) = register_oauth_provider("meta", meta_oauth.clone());
    let Credential::OAuth(m_cred) = m_models
        .login(
            "meta",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![]),
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("meta login: {e}"))
    else {
        panic!("expected oauth");
    };
    assert_eq!(
        m_cred.access.expose_secret(),
        "meta-api-key",
        "meta minted api key mismatch"
    );
    assert_eq!(
        m_cred.refresh.expose_secret(),
        "meta-id-token",
        "meta refresh"
    );
}

async fn assert_xai_flow() {
    // xAI (refresh omits refresh_token, keeps previous)
    let xai_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/device"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "x-dev",
            "user_code": "X-1",
            "verification_uri": "https://accounts.x.ai/device",
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&xai_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(SequenceResponder::new(vec![
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "xai-access-1",
                "refresh_token": "xai-refresh-1",
                "expires_in": 3600
            })),
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "xai-access-2",
                "expires_in": 3600
            })),
        ]))
        .mount(&xai_mock)
        .await;
    let xai_oauth = xai_oauth_with_endpoints(
        &http(),
        &fixed_clock(1_000.0),
        XaiEndpoints {
            device_code_url: format!("{}/device", xai_mock.uri()),
            token_url: format!("{}/token", xai_mock.uri()),
        },
    );
    let (x_models, _) = register_oauth_provider("xai", xai_oauth.clone());
    let Credential::OAuth(x_cred) = x_models
        .login(
            "xai",
            AuthType::OAuth,
            ScriptedInteraction::new(vec![]),
            LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("xai login: {e}"))
    else {
        panic!("expected oauth");
    };
    let x_refreshed = (xai_oauth.refresh)(x_cred, CancellationToken::new())
        .await
        .unwrap_or_else(|e| panic!("xai refresh: {e}"));
    assert_eq!(
        x_refreshed.access.expose_secret(),
        "xai-access-2",
        "xai refreshed access mismatch"
    );
    assert_eq!(
        x_refreshed.refresh.expose_secret(),
        "xai-refresh-1",
        "xai keeps previous refresh token"
    );
}

fn verify_dpop_proof(proof: &str, expected_htu: &str, expected_jti: Option<&str>) {
    let parts: Vec<&str> = proof.split('.').collect();
    assert_eq!(parts.len(), 3, "DPoP proof must have 3 JWT parts");
    let hdr_bytes = URL_SAFE_NO_PAD
        .decode(parts[0])
        .unwrap_or_else(|e| panic!("hdr b64: {e}"));
    let header: Value =
        serde_json::from_slice(&hdr_bytes).unwrap_or_else(|e| panic!("hdr json: {e}"));
    let pay_bytes = URL_SAFE_NO_PAD
        .decode(parts[1])
        .unwrap_or_else(|e| panic!("pay b64: {e}"));
    let payload: Value =
        serde_json::from_slice(&pay_bytes).unwrap_or_else(|e| panic!("pay json: {e}"));
    let sig = URL_SAFE_NO_PAD
        .decode(parts[2])
        .unwrap_or_else(|e| panic!("sig b64: {e}"));
    assert_eq!(sig.len(), 64, "ES256 raw R||S must be 64 bytes");
    assert_eq!(header["typ"], "dpop+jwt", "DPoP header typ mismatch");
    assert_eq!(header["alg"], "ES256", "DPoP header alg mismatch");
    assert_eq!(payload["htu"], expected_htu, "DPoP payload htu mismatch");
    assert_eq!(payload["htm"], "POST", "DPoP payload htm mismatch");
    if let Some(jti) = expected_jti {
        assert_eq!(payload["jti"], jti, "DPoP payload jti mismatch");
    }
    let x = URL_SAFE_NO_PAD
        .decode(
            header["jwk"]["x"]
                .as_str()
                .unwrap_or_else(|| panic!("missing jwk.x")),
        )
        .unwrap_or_else(|e| panic!("x bytes: {e}"));
    let y = URL_SAFE_NO_PAD
        .decode(
            header["jwk"]["y"]
                .as_str()
                .unwrap_or_else(|| panic!("missing jwk.y")),
        )
        .unwrap_or_else(|e| panic!("y bytes: {e}"));
    let mut public_key = Vec::with_capacity(65);
    public_key.push(0x04);
    public_key.extend_from_slice(&x);
    public_key.extend_from_slice(&y);
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, public_key)
        .verify(signing_input.as_bytes(), &sig)
        .unwrap_or_else(|e| panic!("DPoP signature must verify: {e}"));
}

fn ultra_token_response(n: usize, nonce_sink: &Arc<Mutex<String>>) -> ResponseTemplate {
    match n {
        0 => {
            let nonce = nonce_sink
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let id_token = jwt_with_payload(&json!({
                "iss": "https://accounts.google.com",
                "aud": "synthetic-client-id",
                "nonce": nonce,
                "exp": 1_800_000_000
            }));
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "ultra-access-1",
                "refresh_token": "ultra-refresh-1",
                "expires_in": 3599,
                "scope": "openid email profile https://www.googleapis.com/auth/generative-language.peruserquota",
                "id_token": id_token
            }))
        }
        1 => ResponseTemplate::new(400)
            .insert_header("dpop-nonce", "server-nonce-1")
            .set_body_json(json!({"error": "use_dpop_nonce"})),
        2 => ResponseTemplate::new(400)
            .insert_header("date", "Fri, 01 Jan 2027 00:00:00 GMT")
            .set_body_json(json!({"error": "invalid_dpop_proof"})),
        _ => ResponseTemplate::new(200)
            .insert_header("dpop-nonce", "server-nonce-2")
            .set_body_json(json!({
                "access_token": "ultra-access-2",
                "expires_in": 3599
            })),
    }
}

#[tokio::test]
async fn oauth_google_ultra() {
    let client = GoogleAiUltraClient {
        client_id: String::from("synthetic-client-id"),
        client_secret: SecretString::from(String::from("ultra-secret-marker")),
    };
    assert!(
        !format!("{client:?}").contains("ultra-secret-marker"),
        "client_secret leaked in Debug"
    );

    let mock = MockServer::start().await;
    let token_url = format!("{}/token", mock.uri());
    let nonce_holder = Arc::new(Mutex::new(String::new()));
    let captured_dpop = Arc::new(Mutex::new(Vec::<String>::new()));
    let nonce_sink = Arc::clone(&nonce_holder);
    let dpop_sink = Arc::clone(&captured_dpop);
    let call_count = Arc::new(AtomicUsize::new(0));
    let call_counter = Arc::clone(&call_count);

    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(move |req: &Request| {
            let n = call_counter.fetch_add(1, Ordering::SeqCst);
            if let Some(dpop) = req.headers.get("dpop").and_then(|v| v.to_str().ok()) {
                dpop_sink
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(dpop.to_owned());
            }
            ultra_token_response(n, &nonce_sink)
        })
        .mount(&mock)
        .await;

    let oauth = google_ai_ultra_oauth_with_endpoints(
        &http(),
        client,
        &fixed_clock(1_700_000_000_000.0),
        GoogleAiUltraEndpoints {
            authorize_url: format!("{}/authorize", mock.uri()),
            token_url: token_url.clone(),
        },
    );
    let (models, store) = register_oauth_provider("google-ai-ultra", oauth.clone());
    let nonce_capture = Arc::clone(&nonce_holder);
    let interaction = ScriptedInteraction::with_event_hook(
        vec![],
        Arc::new(move |event| {
            if let AuthEvent::AuthUrl { url, .. } = event {
                let state = query_param(url, "state").expect("state");
                let nonce = query_param(url, "nonce").expect("nonce");
                let redirect = query_param(url, "redirect_uri").expect("redirect_uri");
                *nonce_capture
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = nonce;
                tokio::spawn(async move {
                    drop(reqwest::get(format!("{redirect}?code=ultra-code&state={state}")).await);
                });
            }
        }),
    );
    let Credential::OAuth(cred) = models
        .login(
            "google-ai-ultra",
            AuthType::OAuth,
            interaction,
            LoginOptions::default(),
        )
        .await
        .expect("ultra login")
    else {
        panic!("expected oauth");
    };
    let expected_jti = URL_SAFE_NO_PAD.encode(digest(&SHA256, b"ultra-code").as_ref());
    let proofs = captured_dpop
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    verify_dpop_proof(&proofs[0], &token_url, Some(&expected_jti));

    // Refresh handles both use_dpop_nonce and invalid_dpop_proof Date skew retry.
    let refreshed = (oauth.refresh)(cred.clone(), CancellationToken::new())
        .await
        .expect("ultra refresh");
    assert_eq!(refreshed.access.expose_secret(), "ultra-access-2");
    assert_eq!(
        refreshed.extra.get("dpopNonce").and_then(Value::as_str),
        Some("server-nonce-2")
    );
    let auth = (oauth.to_auth)(&refreshed).await.expect("ultra to_auth");
    assert_eq!(
        auth.headers.and_then(|h| h
            .get("Authorization")
            .and_then(Value::as_str)
            .map(str::to_owned)),
        Some(String::from("Bearer ultra-access-2"))
    );

    assert_ultra_malformed_dpop(&oauth, &cred).await;
    assert_ultra_redaction_and_omission(&cred, &store).await;
}

async fn assert_ultra_malformed_dpop(oauth: &OAuthAuth, cred: &OAuthCredential) {
    // Invalid stored DPoP JWK fails cleanly with zero writes (both direct refresh and get_auth).
    let mut bad_cred = cred.clone();
    bad_cred.expires = 0.0;
    bad_cred
        .extra
        .insert(String::from("dpopKey"), json!({"kty": "EC"}));
    assert!(
        (oauth.refresh)(bad_cred.clone(), CancellationToken::new())
            .await
            .is_err(),
        "malformed dpopKey must fail direct refresh"
    );
    let mut bad_opts = CreateModelsOptions::default();
    let bad_store = Arc::new(InMemoryCredentialStore::new());
    let bad_seed = bad_cred.clone();
    bad_store
        .modify(
            "google-ai-ultra",
            Box::new(move |_| Box::pin(async move { Ok(Some(Credential::OAuth(bad_seed))) })),
        )
        .await
        .unwrap_or_else(|e| panic!("seed bad dpop: {e}"));
    let bad_credentials: Arc<dyn CredentialStore> =
        Arc::<InMemoryCredentialStore>::clone(&bad_store);
    bad_opts.credentials = Some(bad_credentials);
    bad_opts.clock = Some(fixed_clock(1_700_000_000_000.0));
    let bad_models = create_models(bad_opts);
    let bad_model: Model = serde_json::from_value(json!({
        "id": "m1",
        "name": "M1",
        "api": "google-interactions",
        "provider": "google-ai-ultra",
        "baseUrl": "https://example.invalid",
        "input": ["text"],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "reasoning": false,
        "contextWindow": 1000,
        "maxTokens": 100
    }))
    .unwrap_or_else(|e| panic!("model: {e}"));
    bad_models.set_provider(Arc::new(
        create_provider(ProviderSpec {
            id: String::from("google-ai-ultra"),
            name: Some(String::from("Google AI Ultra plan")),
            base_url: None,
            headers: None,
            auth: ProviderAuth {
                api_key: None,
                oauth: Some(oauth.clone()),
            },
            models: vec![AnyModel::Chat(Box::new(bad_model))],
            api: Some(ApiDispatch::Single(Arc::new(NoopChat))),
            images: std::collections::BTreeMap::new(),
            classifiers: std::collections::BTreeMap::new(),
            fetch_models: None,
            filter_models: None,
            filter_all_models: None,
        })
        .unwrap_or_else(|e| panic!("provider: {e}")),
    ));
    let Err(get_auth_err) = bad_models
        .get_auth(
            ovo_ai::models::ProviderOrModel::Id("google-ai-ultra"),
            &ovo_ai::auth::resolve::AuthResolutionOverrides::default(),
        )
        .await
    else {
        panic!("malformed dpopKey must fail get_auth");
    };
    assert_eq!(get_auth_err.code, ModelsErrorCode::Oauth, "dpop error code");
    assert_eq!(
        bad_store
            .read("google-ai-ultra")
            .await
            .unwrap_or_else(|e| panic!("read: {e}")),
        Some(Credential::OAuth(bad_cred)),
        "malformed dpopKey must leave stored credential unchanged"
    );
}

async fn assert_ultra_redaction_and_omission(
    cred: &OAuthCredential,
    store: &Arc<InMemoryCredentialStore>,
) {
    // Echoed client_secret in token error body is redacted.
    let err_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": "invalid_client",
            "error_description": "rejected ultra-secret-marker"
        })))
        .mount(&err_mock)
        .await;
    let err_oauth = google_ai_ultra_oauth_with_endpoints(
        &http(),
        GoogleAiUltraClient {
            client_id: String::from("synthetic-client-id"),
            client_secret: SecretString::from(String::from("ultra-secret-marker")),
        },
        &fixed_clock(1_700_000_000_000.0),
        GoogleAiUltraEndpoints {
            authorize_url: format!("{}/authorize", err_mock.uri()),
            token_url: format!("{}/token", err_mock.uri()),
        },
    );
    let Err(refresh_err) = (err_oauth.refresh)(cred.clone(), CancellationToken::new()).await else {
        panic!("400 must fail");
    };
    assert!(
        !refresh_err.to_string().contains("ultra-secret-marker"),
        "client_secret leaked in refresh error: {refresh_err}"
    );
    assert!(
        store
            .read("google-ai-ultra")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_some(),
        "ultra credential remains stored"
    );

    // Default builtin_models omits google-ai-ultra unless explicitly registered.
    let default_models = builtin_models(CreateModelsOptions::default(), &http())
        .unwrap_or_else(|e| panic!("builtins: {e}"));
    assert!(
        default_models.get_provider("google-ai-ultra").is_none(),
        "default builtins omit google-ai-ultra"
    );
}
