//! Secret-bearing values never appear in `Debug` output — `api_key`
//! fields, `AuthResult`, env snapshots and headers print names only.

use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::gcp::{CachedToken, GcpCredentials, TokenCache};
use ovo_ai::auth::types::{AuthResult, ModelAuth};
use ovo_ai::options::{RequestOptions, StreamOptions};
use serde_json::json;

#[test]
fn secrets_are_redacted_in_debug_output() {
    let key = "sk-secret-123";
    let token = "tok-456";

    let stream = {
        let mut value = StreamOptions::default();
        value.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        value.headers = Some(
            json!({"authorization": format!("Bearer {token}")})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        value
    };
    let request = {
        let mut value = RequestOptions::default();
        value.api_key = stream.api_key.clone();
        value.headers = stream.headers.clone();
        value
    };
    let auth = AuthResult {
        auth: ModelAuth {
            api_key: stream.api_key.clone(),
            headers: stream.headers.clone(),
            ..ModelAuth::default()
        },
        env: None,
        source: Some(String::from("test")),
    };
    let env = MapEnv::new([
        (String::from("SECRET"), String::from(key)),
        (String::from("TOKEN"), String::from(token)),
    ]);
    let parts = ovo_ai::models::RequestParts {
        api_key: stream.api_key.clone(),
        headers: stream.headers.clone(),
        env: None,
        identity: None,
    };

    for (label, debug) in [
        ("StreamOptions", format!("{stream:?}")),
        ("RequestOptions", format!("{request:?}")),
        ("AuthResult", format!("{auth:?}")),
        ("MapEnv", format!("{env:?}")),
        ("RequestParts", format!("{parts:?}")),
    ] {
        assert!(!debug.contains(key), "{label} leaked the key: {debug}");
        assert!(!debug.contains(token), "{label} leaked the token: {debug}");
    }
    // The assertions above could pass vacuously if Debug dropped the
    // fields entirely — the key sites must show a redaction marker.
    for (label, debug) in [
        ("StreamOptions", format!("{stream:?}")),
        ("RequestOptions", format!("{request:?}")),
        ("AuthResult", format!("{auth:?}")),
        ("RequestParts", format!("{parts:?}")),
    ] {
        assert!(
            debug.contains("<redacted>") || debug.contains("[REDACTED]"),
            "{label} shows no redaction marker: {debug}"
        );
    }
}

#[test]
fn gcp_credentials_and_tokens_are_redacted_in_debug_output() {
    let private_key = "pem-private-key-secret";
    let client_secret = "client-secret-value";
    let refresh_token = "refresh-token-value";
    let access_token = "access-token-value";

    let client_email = "svc@example.test";
    let client_id = "client-id";
    let service_account = GcpCredentials::ServiceAccount {
        client_email: String::from(client_email),
        private_key: String::from(private_key),
    };
    let authorized_user = GcpCredentials::AuthorizedUser {
        client_id: String::from(client_id),
        client_secret: String::from(client_secret),
        refresh_token: String::from(refresh_token),
    };
    let cache = TokenCache::new();
    cache.insert(
        "cache-key",
        CachedToken {
            access_token: String::from(access_token),
            expires_at_ms: 1,
        },
    );

    for (label, debug) in [
        ("service account", format!("{service_account:?}")),
        ("authorized user", format!("{authorized_user:?}")),
        ("token cache", format!("{cache:?}")),
    ] {
        for secret in [
            private_key,
            client_secret,
            refresh_token,
            access_token,
            client_email,
            client_id,
        ] {
            assert!(
                !debug.contains(secret),
                "{label} leaked a credential or token: {debug}"
            );
        }
    }
}

#[test]
fn token_cache_does_not_reuse_a_token_inside_the_refresh_margin() {
    let cache = TokenCache::new();
    cache.insert(
        "key",
        CachedToken {
            access_token: String::from("stale"),
            expires_at_ms: 1_000,
        },
    );
    assert_eq!(cache.get("key", 0, 1_000), None);
    assert_eq!(cache.get("key", 0, 1_001), None);

    cache.insert(
        "key",
        CachedToken {
            access_token: String::from("fresh"),
            expires_at_ms: 2_000,
        },
    );
    assert_eq!(cache.get("key", 0, 999).as_deref(), Some("fresh"));
}

#[test]
fn google_wire_requests_redact_auth_headers_in_debug_output() {
    let api_key = "google-debug-key";
    let bearer = "google-debug-token";
    let headers = json!({
        "x-goog-api-key": api_key,
        "authorization": format!("Bearer {bearer}"),
        "content-type": "application/json"
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    let google = ovo_ai::api::google_generative_ai::GoogleRequest {
        url_base: String::from("https://generativelanguage.googleapis.com/v1"),
        headers: headers.clone(),
        params: serde_json::Map::new(),
    };
    let vertex = ovo_ai::api::google_vertex::VertexRequest {
        url: String::from("https://aiplatform.googleapis.com/v1"),
        headers,
        body: Vec::new(),
    };

    for (label, debug) in [
        ("GoogleRequest", format!("{google:?}")),
        ("VertexRequest", format!("{vertex:?}")),
    ] {
        assert!(!debug.contains(api_key), "{label} leaked the key: {debug}");
        assert!(
            !debug.contains(bearer),
            "{label} leaked the bearer token: {debug}"
        );
    }
}

/// The adapters derive `Debug` through the shared HTTP client. Its proxy
/// configuration can carry a process env snapshot, so values such as provider
/// API keys must never appear through that chain.
#[test]
fn google_adapters_redact_http_env_values_in_debug_output() {
    use std::sync::Arc;

    use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
    use ovo_ai::api::google_vertex::GoogleVertexApi;
    use ovo_ai::auth::file_read::NoFileRead;
    use ovo_ai::http::client::{HttpClient, HttpClientConfig};

    let gemini_key = "debug-gemini-env-secret";
    let vertex_key = "debug-vertex-env-secret";
    let mut env = serde_json::Map::new();
    env.insert(String::from("GEMINI_API_KEY"), json!(gemini_key));
    env.insert(String::from("GOOGLE_CLOUD_API_KEY"), json!(vertex_key));
    let mut config = HttpClientConfig::default();
    config.env = Some(env);
    config.idle_timeout = None;
    let http = Arc::new(HttpClient::new(config));
    let gemini = GoogleGenerativeAiApi::new(Arc::clone(&http));
    let vertex = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));

    for (label, debug) in [
        ("gemini", format!("{gemini:?}")),
        ("vertex", format!("{vertex:?}")),
    ] {
        assert!(
            !debug.contains(gemini_key),
            "{label} leaked Gemini key: {debug}"
        );
        assert!(
            !debug.contains(vertex_key),
            "{label} leaked Vertex key: {debug}"
        );
    }
}

#[cfg(feature = "http")]
#[tokio::test]
async fn redaction_preserves_offline_response_ids() {
    use std::sync::Arc;

    use futures::StreamExt;
    use ovo_ai::models::{CreateModelsOptions, create_models};
    use ovo_ai::options::{DeferredRequest, SimpleStreamOptions};
    use ovo_ai::stream::AssistantMessageEvent;
    use ovo_ai::types::content::StopReason;
    use ovo_ai::types::context::Context;
    use ovo_testkit::faux::{
        FauxDeferredOptions, FauxOptions, FauxResponseStep, faux_assistant_message, faux_provider,
        faux_text,
    };

    let faux = faux_provider(FauxOptions {
        deferred: Some(FauxDeferredOptions::default()),
        ..FauxOptions::default()
    })
    .unwrap_or_else(|error| panic!("faux provider: {error}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let id = format!("{}u0041", "\\".repeat(256));
    let mut message = faux_assistant_message(vec![faux_text("ready")]);
    message.response_id = Some(id.clone());
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(message.clone())),
        FauxResponseStep::Message(Box::new(message)),
    ]);
    let model = faux.get_model();
    let context = Context::default();
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Enabled(true));
    let pending = models
        .stream_simple(model, &context, Some(submit))
        .result()
        .await;
    assert_eq!(pending.stop_reason, StopReason::Deferred, "faux submission");
    let handle = pending.deferred.unwrap_or_else(|| panic!("missing handle"));
    for (path, mut stream) in [
        ("deferred", models.stream_deferred(model, &handle, None)),
        ("ordinary", models.stream_simple(model, &context, None)),
    ] {
        assert_eq!(
            stream.next().await,
            Some(AssistantMessageEvent::Start),
            "{path} start"
        );
        loop {
            assert_eq!(
                stream.partial().response_id.as_ref(),
                Some(&id),
                "{path} partial"
            );
            if stream.next().await.is_none() {
                break;
            }
        }
        let result = stream.result().await;
        assert_eq!(result.stop_reason, StopReason::Stop, "{path} result");
        assert_eq!(result.response_id.as_ref(), Some(&id), "{path} result");
    }
}

#[cfg(feature = "http")]
mod echoes {
    use std::sync::Arc;

    use futures::StreamExt;
    use ovo_ai::api::pi_messages::PiMessagesApi;
    use ovo_ai::auth::env::MapEnv;
    use ovo_ai::http::client::{HttpClient, HttpClientConfig};
    use ovo_ai::options::StreamOptions;
    use ovo_ai::provider::{ChatApi, Provider};
    use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
    use ovo_ai::transcript::normalize_context;
    use ovo_ai::types::content::StopReason;
    use ovo_ai::types::message::AssistantMessage;
    use ovo_ai::types::model::Model;
    use ovo_testkit::support::vector;
    use serde_json::{Value, json};
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::pi_messages_stream::{assert_secret_free, scrub_diagnostic_times};

    fn local_fixture(
        server: &MockServer,
        fixture: &Value,
    ) -> (Model, ovo_ai::types::context::Context) {
        let mut model: Model = serde_json::from_value(fixture["model"].clone())
            .unwrap_or_else(|error| panic!("fixture model: {error}"));
        model.base_url = server.uri();
        let context = serde_json::from_value(fixture["context"].clone())
            .unwrap_or_else(|error| panic!("fixture context: {error}"));
        (model, context)
    }

    async fn captured(server: &MockServer) -> Vec<wiremock::Request> {
        server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("request recording disabled"))
    }

    async fn observe(
        mut stream: AssistantStream,
        marker: &str,
        expected: StopReason,
    ) -> AssistantMessage {
        let mut errors = 0;
        assert_secret_free(stream.partial(), marker);
        while let Some(event) = stream.next().await {
            let partial = stream.partial();
            assert_secret_free(&event, marker);
            assert_secret_free(partial, marker);
            if let AssistantMessageEvent::Error { error_message, .. } = event {
                errors += 1;
                assert_eq!(
                    partial.error_message.as_ref(),
                    Some(&error_message),
                    "partial and terminal event disagree"
                );
            }
        }
        let result = stream.result().await;
        assert_secret_free(&result, marker);
        assert_eq!(errors, 1, "one error event per failed stream");
        assert_eq!(result.stop_reason, expected, "terminal classification");
        result
    }

    const EFFORT: &str = "syntheticEffort";

    async fn effort_denial(
        fixture: &Value,
        header: &str,
        stream: impl Fn(Model, ovo_ai::transcript::TranscriptContext, StreamOptions) -> AssistantStream,
    ) {
        for (original, key, expected) in [
            (EFFORT, "unrelatedKey", EFFORT),
            ("unrelatedKey", EFFORT, "<redacted>"),
        ] {
            let server = MockServer::start().await;
            let (mut model, context) = local_fixture(&server, fixture);
            model.reasoning = true;
            model
                .compat
                .get_or_insert_default()
                .insert("supportsMidConvoEffort".into(), true.into());
            let value = if header == "authorization" {
                format!("Bearer {key}")
            } else {
                key.to_owned()
            };
            let mut base = StreamOptions::default();
            base.api_key = Some(original.into());
            base.headers = Some(serde_json::Map::from_iter([(header.into(), json!(value))]));
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"denied"}})),
                )
                .mount(&server)
                .await;
            let result = observe(
                stream(model, normalize_context(&context), base),
                key,
                StopReason::Error,
            )
            .await;
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 1, "one effort request");
            assert_eq!(requests[0].headers[header], value, "effective header");
            assert_eq!(
                result.provider_thinking_level.as_deref(),
                Some(expected),
                "request effort"
            );
            assert!(
                result
                    .error_message
                    .as_deref()
                    .is_some_and(|text| text.contains("denied")),
                "clean denial"
            );
        }
    }

    #[tokio::test]
    async fn anthropic_effort_uses_request_headers() {
        use ovo_ai::api::anthropic_messages::{AnthropicMessagesApi, AnthropicOptions};
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        effort_denial(
            &vector("vectors/ai/anthropic-stream.json"),
            "x-api-key",
            |model, context, base| {
                let mut options = AnthropicOptions::default();
                options.base = base;
                options.thinking_enabled = Some(true);
                options.effort = Some(EFFORT.into());
                api.stream_with(&model, context, options)
            },
        )
        .await;
    }

    fn responses_effort(
        mut model: Model,
        context: ovo_ai::transcript::TranscriptContext,
        base: StreamOptions,
    ) -> AssistantStream {
        use ovo_ai::api::openai_responses::{OpenAiResponsesApi, OpenAiResponsesOptions};
        use ovo_ai::types::model::{ThinkingLevel, ThinkingLevelMapValue};
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        model.thinking_level_map.get_or_insert_default().high =
            Some(ThinkingLevelMapValue::Value(EFFORT.into()));
        let mut options = OpenAiResponsesOptions::default();
        options.base = base;
        options.reasoning_effort = Some(ThinkingLevel::High);
        api.stream_with(&model, context, options)
    }

    #[tokio::test]
    async fn responses_effort_uses_request_headers() {
        effort_denial(
            &vector("vectors/ai/openai-responses-stream.json")["cases"][0],
            "authorization",
            responses_effort,
        )
        .await;
    }

    #[tokio::test]
    async fn responses_effort_on_invalid_url() {
        use ovo_ai::api::openai_responses::{OpenAiResponsesApi, OpenAiResponsesOptions};
        use ovo_ai::types::model::ThinkingLevel;

        let server = MockServer::start().await;
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let (mut model, context) = local_fixture(&server, fixture);
        model
            .compat
            .get_or_insert_default()
            .insert("supportsMidConvoEffort".into(), true.into());
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::default()));
        let mut options = OpenAiResponsesOptions::default();
        options.reasoning_effort = Some(ThinkingLevel::High);
        let mut stream = api.stream_with(&model, normalize_context(&context), options);
        assert!(
            matches!(
                stream.next().await,
                Some(AssistantMessageEvent::Error { .. })
            ),
            "missing key must fail before start"
        );
        assert_eq!(
            stream.partial().provider_thinking_level.as_deref(),
            Some("high"),
            "effort on error partial"
        );
        let message = stream.result().await;
        assert_eq!(
            message.error_message.as_deref(),
            Some("No API key for provider: openai"),
            "missing key error"
        );
        assert_eq!(
            message.provider_thinking_level.as_deref(),
            Some("high"),
            "effort on result"
        );

        model.base_url = "invalid".into();
        for (key, expected) in [("unrelatedKey", EFFORT), (EFFORT, "<redacted>")] {
            let mut base = StreamOptions::default();
            base.api_key = Some(key.into());
            let invalid_url = responses_effort(model.clone(), normalize_context(&context), base);
            let result = observe(invalid_url, key, StopReason::Error).await;
            assert_eq!(result.error_message.as_deref(), Some("Invalid URL"));
            assert_eq!(result.provider_thinking_level.as_deref(), Some(expected));
        }
        assert!(captured(&server).await.is_empty());
    }

    /// parity: AI-API-PI-MESSAGES
    async fn pi_echo(marker: &str) {
        let server = MockServer::start().await;
        let token = format!("{marker}%+ \"\\end");
        let body = json!({"error":{
            "message":format!("echo {token} overridden"),
            "details":[{&token:[true,42,&token]}]
        }});
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(body))
            .mount(&server)
            .await;
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        let (model, context) = local_fixture(&server, &fixture);
        let mut options = StreamOptions::default();
        options.api_key = Some("overridden".to_owned().into());
        options.headers =
            json!({"Cf-Aig-Authorization":format!(" bEaReR {token} "), "Authorization":null})
                .as_object()
                .cloned();
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let result = observe(
            api.stream(&model, normalize_context(&context), options),
            marker,
            StopReason::Error,
        )
        .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "pi denial request count");
        assert_eq!(
            requests[0].headers["cf-aig-authorization"],
            format!("bEaReR {token}"),
            "effective gateway header"
        );
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "deleted authorization was sent"
        );
        assert_eq!(
            result.error_message.as_deref(),
            Some("400 Bad Request: echo <redacted> overridden"),
            "deleted credentials must not be masked"
        );
        assert_eq!(
            json!(result)["diagnostics"][0]["details"]["error"]["details"],
            json!([{"<redacted>":[true,42,"<redacted>"]}]),
            "nested provider keys and values"
        );
        server.reset().await;
        let terminal = json!({
            "type":"error","reason":"aborted","usage":ovo_ai::types::usage::Usage::default(),
            "errorMessage":token,"responseId":token,"responseModel":token,
            "providerThinkingLevel":token,
            "rewrite":{"policyId":token,"policyVersion":2,"changed":true,
                "tokenCountChange":0,"messageCountChange":0,"systemPromptChanged":false}
        });
        let copy = marker.replace("echo", "copy");
        let content = format!("{copy}\nmodel");
        let delta = json!({"type":"text_delta","contentIndex":0,"delta":content});
        let events = format!(
            "data: {{\"type\":\"start\"}}\n\ndata: {{\"type\":\"text_start\",\"contentIndex\":0}}\n\ndata: {delta}\n\ndata: {terminal}\n\n"
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
            .mount(&server)
            .await;
        let mut abort_options = StreamOptions::default();
        abort_options.api_key = Some(token.clone().into());
        let content_key = format!(r"{copy}\nmodel");
        abort_options.headers = json!({"x-api-key":content_key}).as_object().cloned();
        let abort_result = observe(
            api.stream(&model, normalize_context(&context), abort_options),
            marker,
            StopReason::Aborted,
        )
        .await;
        let abort_requests = captured(&server).await;
        assert_eq!(abort_requests.len(), 1, "pi abort request count");
        assert_eq!(
            abort_requests[0].headers["authorization"],
            format!("Bearer {token}"),
            "pi bearer on the wire"
        );
        assert_eq!(
            abort_requests[0].headers["x-api-key"], content_key,
            "pi content control key on wire"
        );
        assert_pi_abort(&abort_result, &content);
    }

    fn assert_pi_abort(result: &AssistantMessage, content: &str) {
        let message = json!(result);
        assert_eq!(
            message["content"][0]["text"], content,
            "model text survives"
        );
        for key in [
            "errorMessage",
            "responseId",
            "responseModel",
            "providerThinkingLevel",
        ] {
            assert_eq!(message[key], "<redacted>", "{key}");
        }
        assert_eq!(
            message["diagnostics"][0]["details"]["policyId"], "<redacted>",
            "rewrite policy"
        );
    }

    const HEADERS: [&str; 5] = [
        "AuThOrIzAtIoN",
        "Api-Key",
        "X-Api-Key",
        "X-Goog-Api-Key",
        "Cf-Aig-Authorization",
    ];

    fn options(marker: &str, api: &str) -> StreamOptions {
        let mut options = StreamOptions::default();
        let key = if api == "openai-codex-responses" {
            // This matrix verifies one POST per HTTP or SSE failure.
            options.transport = Some(ovo_ai::options::Transport::Sse);
            crate::codex::token(&format!("{marker}account"))
        } else {
            format!("{marker}default")
        };
        options.api_key = Some(key.into());
        options.max_retries = Some(0);
        options.headers = Some(
            HEADERS
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let token = format!("{marker}{i}%+ \"\\end");
                    ((*name).to_owned(), json!(format!(" bEaReR {token} ")))
                })
                .collect(),
        );
        options
    }

    fn echoes(request: &wiremock::Request, marker: &str, api: &str) -> Vec<String> {
        let mut forms = Vec::new();
        for (i, name) in HEADERS.iter().enumerate() {
            let value = request.headers[*name]
                .to_str()
                .unwrap_or_else(|error| panic!("invalid {name}: {error}"));
            let expected = match (api, i) {
                ("bedrock-converse-stream", 0) => format!("Bearer {marker}default"),
                ("openai-codex-responses", 0) => {
                    let account = format!("{marker}account");
                    assert_eq!(
                        request.headers["chatgpt-account-id"], account,
                        "routing account"
                    );
                    let token = crate::codex::token(&account);
                    forms.push(account);
                    format!("Bearer {token}")
                }
                _ => format!("bEaReR {marker}{i}%+ \"\\end"),
            };
            assert_eq!(value, expected, "effective {name} on {api}");
            let (_, token) = value
                .split_once(' ')
                .unwrap_or_else(|| panic!("expected bearer"));
            for text in [value, token] {
                forms.push(text.to_owned());
                let encoded: String =
                    url::form_urlencoded::byte_serialize(text.as_bytes()).collect();
                if encoded != text {
                    forms.push(encoded);
                }
            }
        }
        forms
    }

    struct Route<'a> {
        server: &'a MockServer,
        api: &'a str,
        stream: &'a (dyn Fn(StreamOptions) -> AssistantStream + Sync),
    }

    impl Route<'_> {
        async fn invoke(&self, marker: &str, response: ResponseTemplate) -> (Value, Vec<String>) {
            self.server.reset().await;
            Mock::given(method("POST"))
                .respond_with(response)
                .mount(self.server)
                .await;
            let stream = (self.stream)(options(marker, self.api));
            let mut result = observe(stream, marker, StopReason::Error).await;
            let requests = captured(self.server).await;
            assert_eq!(
                requests.len(),
                1,
                "{}: {:?}",
                self.api,
                result.error_message
            );
            result.timestamp = 0;
            result.duration_ms = None;
            let mut message = json!(result);
            scrub_diagnostic_times(&mut message);
            (message, echoes(&requests[0], marker, self.api))
        }

        async fn control(&self, marker: &str, response: ResponseTemplate) -> Vec<String> {
            let (control, forms) = self.invoke(marker, response.clone()).await;
            let (other, _) = self.invoke("different-marker", response).await;
            assert_eq!(control, other, "clean control for {}", self.api);
            forms
        }
    }

    fn stop(api: &str, text: &str) -> String {
        match api {
            "anthropic-messages" => format!(
                "event: message_delta\ndata: {}\n\n",
                json!({"type":"message_delta","delta":{"stop_reason":text}})
            ),
            "openai-completions" | "mistral-conversations" => format!(
                "data: {}\n\n",
                json!({"id":text,"choices":[{"finish_reason":text,"delta":{"content":"sk-synthetic-content"}}]})
            ),
            "openai-codex-responses" => format!(
                "data: {}\n\n",
                json!({"type":"response.incomplete","response":{"id":text,"status":"incomplete","incomplete_details":{"reason":text}}})
            ),
            "openai-responses" | "azure-openai-responses" => format!(
                "data: {}\n\n",
                json!({"type":"response.completed","response":{"id":text,"status":text}})
            ),
            "google-generative-ai" | "google-vertex" => format!(
                "data: {}\n\n",
                json!({"responseId":text,"candidates":[{"finishReason":text}]})
            ),
            other => panic!("uncovered api {other}"),
        }
    }

    async fn route_limits(route: &Route<'_>, marker: &str, forms: &[String]) {
        let api = route.api;
        let overflow = ResponseTemplate::new(400).set_body_raw(
            format!("{}{marker}", "a".repeat(65537 - marker.len())),
            "application/json",
        );
        let (withheld, _) = route.invoke(marker, overflow).await;
        assert!(
            withheld["errorMessage"]
                .as_str()
                .is_some_and(|text| text.contains("response body exceeded 65536 bytes")),
            "wrong overflow message on {api}"
        );
        let (start, tail) = match api {
            "openai-completions" | "openai-responses" | "azure-openai-responses" => {
                (r#"{"message":""#, 10)
            }
            "mistral-conversations" => (r#"{"error":{"message":""#, 11),
            _ => return,
        };
        let padding = format!("😀{}", "a".repeat(3992 - start.len()));
        let cut = |text: &str| {
            ResponseTemplate::new(400)
                .set_body_json(json!({"error":{"message":format!("{padding}{text}tail")}}))
        };
        let (want, _) = route.invoke("different-marker", cut("<redacted>")).await;
        let suffix = format!("{start}{padding}<redac... [truncated {tail} chars]");
        assert!(
            want["errorMessage"]
                .as_str()
                .is_some_and(|text| text.ends_with(&suffix)),
            "UTF-16 cut for {api}"
        );
        for form in forms {
            let (got, _) = route.invoke(marker, cut(form)).await;
            assert_eq!(got, want, "body cut for {api}");
        }
    }

    async fn route(server: &MockServer, provider: &dyn Provider, model: &Model, marker: &str) {
        let api = model.api.as_str();
        let context = serde_json::from_value(
            json!({"messages":[{"role":"user","content":"hi","timestamp":0}]}),
        )
        .unwrap_or_else(|error| panic!("context: {error}"));
        let route = Route {
            server,
            api,
            stream: &|opts| provider.stream(model, normalize_context(&context), opts),
        };
        #[cfg(feature = "bedrock")]
        if api == "bedrock-converse-stream" {
            return bedrock_route(marker, &route).await;
        }
        let http = |text: &str| {
            ResponseTemplate::new(400)
                .set_body_json(json!({"error":{"message":format!("echo|{text}|{text}")}}))
        };
        let forms = route.control(marker, http("permission denied")).await;
        route_limits(&route, marker, &forms).await;
        let error = |text: &str| {
            let mut body = json!({"error":{"code":400,"message":text}});
            if api == "openai-codex-responses" {
                body["type"] = json!("error");
            }
            let prefix = if api == "anthropic-messages" {
                "event: error\n"
            } else {
                ""
            };
            ResponseTemplate::new(200)
                .set_body_raw(format!("{prefix}data: {body}\n\n"), "text/event-stream")
        };
        let (denied, _) = route.invoke("different-marker", http("<redacted>")).await;
        let (failed, _) = route.invoke("different-marker", error("<redacted>")).await;
        for form in forms {
            let stream =
                ResponseTemplate::new(200).set_body_raw(stop(api, &form), "text/event-stream");
            let (stopped, _) = route.invoke(marker, stream).await;
            assert_eq!(
                stopped["rawStopReason"],
                if api == "openai-codex-responses" {
                    "incomplete.<redacted>"
                } else {
                    "<redacted>"
                },
                "unknown stop for {api}"
            );
            assert!(
                stopped["errorMessage"]
                    .as_str()
                    .is_some_and(|text| text.contains("<redacted>")),
                "stop error for {api}"
            );
            if matches!(api, "openai-completions" | "mistral-conversations") {
                assert_eq!(
                    stopped["content"][0]["text"], "sk-synthetic-content",
                    "generated text must survive"
                );
            }
            for (actual, expected) in [(http(&form), &denied), (error(&form), &failed)] {
                let (got, _) = route.invoke(marker, actual).await;
                assert_eq!(&got, expected, "{}/{api}", provider.id());
                assert!(
                    got.to_string().contains("<redacted>")
                        || got["errorMessage"] == "Invalid Mistral streaming event",
                    "missing error echo on {api}"
                );
            }
        }
    }

    /// parity: AI-API-CODEX
    async fn routes(marker: &str) {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::new([]));
        let files: Arc<dyn ovo_ai::auth::file_read::FileRead> =
            Arc::new(ovo_ai::auth::file_read::NoFileRead);
        let server = MockServer::start().await;
        for provider in
            ovo_ai::providers::builtin_providers(&http, &env, &files, &ovo_ai::auth::system_clock())
                .unwrap_or_else(|error| panic!("providers: {error}"))
        {
            let models = provider.get_models();
            let mut seen = std::collections::HashSet::new();
            for model in models.iter() {
                if model.api.as_str() == "pi-messages" {
                    // `pi-messages` uses its own SSE/error framing tested in `pi_messages_stream`.
                    continue;
                }
                if seen.insert(model.api.clone()) {
                    let mut local = model.clone();
                    local.base_url = server.uri();
                    route(&server, provider.as_ref(), &local, marker).await;
                }
            }
            if matches!(provider.id(), "github-copilot" | "cloudflare-ai-gateway") {
                for api in [
                    "anthropic-messages",
                    "openai-completions",
                    "openai-responses",
                ] {
                    if seen.insert(api.into()) {
                        let mut local = models[0].clone();
                        local.api = api.into();
                        local.base_url = server.uri();
                        route(&server, provider.as_ref(), &local, marker).await;
                    }
                }
            }
        }
    }

    /// parity: AI-API-ANTHROPIC
    async fn strict_fallback() {
        use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
        let server = MockServer::start().await;
        let phrase = "Too many strict tools (";
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(
                json!({"error":{"type":"invalid_request_error","message":format!("{phrase}42)" )}}),
            ))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        let done = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}});
        let events = format!(
            "event: message_delta\ndata: {done}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
            .mount(&server)
            .await;
        let cases = vector("vectors/ai/anthropic-request.json");
        let fixture = cases["cases"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|v| v["name"] == "strict-tools-prefer")
            .unwrap_or_else(|| panic!("missing strict fixture"));
        let (model, context) = local_fixture(&server, fixture);
        let mut options = StreamOptions::default();
        options.api_key = Some(phrase.to_owned().into());
        options.max_retries = Some(0);
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let mut stream = api.stream(&model, normalize_context(&context), options);
        assert_secret_free(stream.partial(), phrase);
        while let Some(event) = stream.next().await {
            assert_secret_free(&event, phrase);
            assert_secret_free(stream.partial(), phrase);
        }
        let result = stream.result().await;
        assert_secret_free(&result, phrase);
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 2, "strict retry count");
        for (i, request) in requests.iter().enumerate() {
            assert_eq!(
                request.headers["x-api-key"], phrase,
                "strict request credential"
            );
            let body: Value = request
                .body_json()
                .unwrap_or_else(|error| panic!("strict request: {error}"));
            assert_eq!(
                body["tools"][1]["strict"] == true,
                i == 0,
                "strict was not dropped on rebuild"
            );
        }
        assert_eq!(result.stop_reason, StopReason::Stop, "strict retry outcome");
        let diagnostics = result
            .diagnostics
            .unwrap_or_else(|| panic!("missing diagnostic"));
        assert_eq!(diagnostics.len(), 1, "one strict diagnostic");
        assert_eq!(
            diagnostics[0].kind, "anthropic_strict_tools_fallback",
            "fallback kind"
        );
        assert!(
            diagnostics[0]
                .error
                .as_ref()
                .unwrap_or_else(|| panic!("missing diagnostic error"))
                .message
                .contains("<redacted>42)"),
            "fallback message"
        );
    }

    async fn pi_credentials(marker: &str) {
        let server = MockServer::start().await;
        let (model, context) =
            local_fixture(&server, &vector("vectors/ai/pi-messages-stream.json"));
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let route = Route {
            server: &server,
            api: model.api.as_str(),
            stream: &|opts| api.stream(&model, normalize_context(&context), opts),
        };
        let http = |text: &str| {
            ResponseTemplate::new(400).set_body_json(json!({"error":{
                "message":format!("{text}|{text}"),"details":[{(text):[text,1]}]
            }}))
        };
        let failed = |text: &str| {
            let terminal = json!({
                "type":"error","reason":"error","usage":ovo_ai::types::usage::Usage::default(),
                "errorMessage":text,"responseId":text,"responseModel":text,
                "providerThinkingLevel":text,
                "rewrite":{"policyId":text,"policyVersion":2,"changed":true,
                    "tokenCountChange":0,"messageCountChange":0,"systemPromptChanged":false}
            });
            ResponseTemplate::new(200).set_body_raw(
                format!("data: {{\"type\":\"start\"}}\n\ndata: {terminal}\n\n"),
                "text/event-stream",
            )
        };
        let forms = route.control(marker, http("denied")).await;
        route.control(marker, failed("denied")).await;
        let (denied, _) = route.invoke("different-marker", http("<redacted>")).await;
        let (error, _) = route.invoke("different-marker", failed("<redacted>")).await;
        assert_eq!(
            denied["diagnostics"][0]["details"]["error"]["details"],
            json!([{"<redacted>":["<redacted>",1]}]),
            "pi provider fields"
        );
        assert_eq!(
            error["diagnostics"][0]["details"]["policyId"], "<redacted>",
            "pi rewrite"
        );
        let prefix = format!("😀{}", "a".repeat(8184));
        for form in forms {
            for (response, want) in [(http(&form), &denied), (failed(&form), &error)] {
                let (got, _) = route.invoke(marker, response).await;
                assert_eq!(&got, want, "pi independent echo");
            }
            let response =
                ResponseTemplate::new(400).set_body_string(format!("{prefix}{form}tail"));
            let (cut, _) = route.invoke(marker, response).await;
            assert_eq!(
                cut["diagnostics"][0]["details"]["body"],
                format!("{prefix}<redac…"),
                "pi cut"
            );
        }
    }

    #[cfg(feature = "bedrock")]
    fn bedrock_responses(text: &str) -> [ResponseTemplate; 3] {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};

        use crate::bedrock_stream::{event_frame, message_start_frame};

        let exception = Message::new(json!({"message":text}).to_string().into_bytes())
            .add_header(Header::new(
                ":message-type",
                HeaderValue::String("exception".into()),
            ))
            .add_header(Header::new(
                ":exception-type",
                HeaderValue::String("validationException".into()),
            ));
        let mut bytes = message_start_frame();
        write_message_to(&exception, &mut bytes)
            .unwrap_or_else(|error| panic!("exception frame: {error}"));
        let mut stop = message_start_frame();
        stop.extend(event_frame(
            "messageStop",
            &json!({"stopReason":text}).to_string(),
        ));
        stop.extend(event_frame(
            "contentBlockDelta",
            r#"{"contentBlockIndex":0,"delta":{"text":"visible"}}"#,
        ));
        [
            ResponseTemplate::new(403).set_body_json(json!({"message":format!("{text}|{text}")})),
            ResponseTemplate::new(200).set_body_bytes(bytes),
            ResponseTemplate::new(200).set_body_bytes(stop),
        ]
        .map(|response| response.insert_header("x-amzn-requestid", text))
    }

    #[cfg(feature = "bedrock")]
    /// parity: AI-API-BEDROCK
    async fn bedrock(marker: &str) {
        use ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi;

        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, &vector("vectors/ai/bedrock-stream.json"));
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let route = Route {
            server: &server,
            api: model.api.as_str(),
            stream: &|opts| api.stream(&model, normalize_context(&context), opts),
        };
        bedrock_route(marker, &route).await;
    }

    #[cfg(feature = "bedrock")]
    async fn bedrock_route(marker: &str, route: &Route<'_>) {
        let prefix = format!("😀{}", "a".repeat(3992));
        let cut =
            |text: &str| ResponseTemplate::new(403).set_body_string(format!("{prefix}{text}tail"));
        let forms = route.control(marker, cut("denied")).await;
        let (expected_cut, _) = route.invoke("different-marker", cut("<redacted>")).await;
        assert_eq!(
            expected_cut["errorMessage"],
            format!("403: {prefix}<redac... [truncated 8 chars]"),
            "Bedrock cut"
        );
        let mut expected = Vec::new();
        for (clean, masked) in bedrock_responses("denied")
            .into_iter()
            .zip(bedrock_responses("<redacted>"))
        {
            route.control(marker, clean).await;
            let (message, _) = route.invoke("different-marker", masked).await;
            assert_eq!(
                message["diagnostics"][0]["details"]["requestId"], "<redacted>",
                "Bedrock request ID"
            );
            assert!(
                message["errorMessage"]
                    .as_str()
                    .is_some_and(|s| s.contains("<redacted>")),
                "Bedrock error"
            );
            expected.push(message);
        }
        assert_eq!(expected[2]["rawStopReason"], "<redacted>", "Bedrock stop");
        for form in forms {
            let (got, _) = route.invoke(marker, cut(&form)).await;
            assert_eq!(got, expected_cut, "Bedrock independent cut");
            for (response, want) in bedrock_responses(&form).into_iter().zip(&expected) {
                let (message, _) = route.invoke(marker, response).await;
                assert_eq!(&message, want, "Bedrock independent echo");
            }
        }
    }

    async fn limits(marker: &str) {
        use ovo_ai::http::client::{RequestPolicy, SendError};
        let server = MockServer::start().await;
        let client = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        let (model, context) = local_fixture(&server, &fixture);
        let api = PiMessagesApi::new(Arc::clone(&client), Arc::new(MapEnv::new([])));
        let prefix = |units: usize| format!("😀{}", "a".repeat(units - 2));
        let escaped = marker.replace('e', "\\u0065");
        let wire_marker = marker.replace("echo", "wire");
        let wire_token = format!(r"{wire_marker}\nTail");
        let over = "response body exceeded 65536 bytes";
        for (raw, display, pi) in [
            (
                format!("{}{marker}tail", prefix(3994)),
                format!("{}<redac... [truncated 8 chars]", prefix(3994)),
                format!("{}<redacted>tail", prefix(3994)),
            ),
            (
                format!("{}{marker}tail", prefix(8186)),
                format!("{}... [truncated 4200 chars]", prefix(4000)),
                format!("{}<redac…", prefix(8186)),
            ),
            (
                String::from(r#"{  "clean" : [ "unchanged\n" ] }"#),
                String::from(r#"{  "clean" : [ "unchanged\n" ] }"#),
                String::from(r#"{  "clean" : [ "unchanged\n" ] }"#),
            ),
            (
                format!(r#"{{  "{escaped}" : [ "{escaped}" ] }}"#),
                String::from(r#"{"<redacted>":["<redacted>"]}"#),
                String::from("<redacted>"),
            ),
            (
                format!(r#"{{ "message": "{wire_token}", "other": "{escaped}" }}"#),
                String::from(r#"{"message":"<redacted>","other":"<redacted>"}"#),
                String::from("<redacted>"),
            ),
            (
                format!("{}{marker}", "a".repeat(65537 - marker.len())),
                over.to_owned(),
                over.to_owned(),
            ),
        ] {
            server.reset().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(400).set_body_string(&raw))
                .mount(&server)
                .await;
            let err = client
                .post_json(
                    &server.uri(),
                    &bytes::Bytes::new(),
                    &[("X-Api-Key", marker), ("Api-Key", &wire_token)],
                    &RequestPolicy::default(),
                    &tokio_util::sync::CancellationToken::new(),
                    &|| 0.5,
                )
                .await
                .err()
                .unwrap_or_else(|| panic!("expected provider error"));
            let debug = format!("{err:?}");
            assert!(
                !debug.contains(marker) && !debug.contains(&wire_marker),
                "raw HTTP body in Debug"
            );
            let SendError::Provider(http) = err else {
                panic!("expected status error")
            };
            assert_eq!(
                http.message,
                format!("400: {display}"),
                "redact before the 4000-unit cut"
            );
            let full = if raw.starts_with('😀') {
                raw.replace(marker, "<redacted>")
            } else {
                display
            };
            assert_eq!(http.body, Some(full), "public body masked before cutting");
            let mut options = StreamOptions::default();
            options.api_key = Some(marker.to_owned().into());
            let result = observe(
                api.stream(&model, normalize_context(&context), options),
                marker,
                StopReason::Error,
            )
            .await;
            assert_eq!(
                json!(result)["diagnostics"][0]["details"]["body"],
                pi,
                "pi diagnostic text"
            );
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 2, "one HTTP request and one pi request");
            assert_eq!(requests[0].headers["x-api-key"], marker, "HTTP key on wire");
            assert_eq!(
                requests[0].headers["api-key"], wire_token,
                "escaped key on wire"
            );
            assert_eq!(
                requests[1].headers["authorization"],
                format!("Bearer {marker}"),
                "pi key on wire"
            );
        }
    }

    const LIMITS: [(&str, &str); 2] = [
        (
            "subscription_sharing_usage_limit_exceeded",
            "\nCheck your ChatGPT usage: https://chatgpt.com/settings/usage",
        ),
        (
            "subscription_sharing_workplace_individual_usage_limit_exceeded",
            "\nYou've reached your ChatGPT workspace's usage limit. Ask your workspace admin to increase it at admin.openai.com → Workspace → Usage limits.",
        ),
    ];

    async fn bearer_failure(
        api: &dyn ChatApi,
        fixture: &Value,
        response: ResponseTemplate,
        token: &str,
        marker: &str,
    ) -> AssistantMessage {
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, fixture);
        let mut options = StreamOptions::default();
        options.api_key = Some(token.to_owned().into());
        Mock::given(method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        let result = observe(
            api.stream(&model, normalize_context(&context), options),
            marker,
            StopReason::Error,
        )
        .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "one denial request");
        assert_eq!(
            requests[0].headers["authorization"],
            format!("Bearer {token}"),
            "effective bearer on wire"
        );
        result
    }

    #[cfg(feature = "bedrock")]
    async fn decoded_bedrock_code(marker: &str) {
        use ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi;

        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/bedrock-stream.json");
        let code = format!("{marker}Exception");
        let token = format!(r"{code}:\nTail");
        let raw = format!(r#"{{"message":"denied","code":"{token}"}}"#);
        for (bearer, absent, expected) in [
            ("unrelatedBearer", "unrelatedBearer", code.as_str()),
            (token.as_str(), marker, "<redacted>"),
        ] {
            let response =
                ResponseTemplate::new(403).set_body_raw(raw.as_str(), "application/json");
            let result = bearer_failure(&api, &fixture, response, bearer, absent).await;
            assert_eq!(
                result.error_message,
                Some(format!("{expected}: denied")),
                "Bedrock code before the colon"
            );
            let diagnostic = &json!(result)["diagnostics"][0];
            assert_eq!(
                diagnostic["type"], "bedrock_response_failure",
                "Bedrock denial"
            );
            assert_eq!(
                diagnostic["details"],
                json!({"status":403,"errorCode":expected}),
                "original exception classification and displayed code"
            );
        }
    }

    async fn transport_denial(
        headers: &[(&str, &str)],
        sent: &[(&str, &str)],
        raw: &str,
        absent: &str,
    ) -> String {
        use ovo_ai::http::client::{RequestPolicy, SendError};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(raw, "text/plain"))
            .mount(&server)
            .await;
        let error = HttpClient::new(HttpClientConfig::default())
            .post_json(
                &server.uri(),
                &bytes::Bytes::new(),
                headers,
                &RequestPolicy::default(),
                &tokio_util::sync::CancellationToken::new(),
                &|| 0.5,
            )
            .await
            .err()
            .unwrap_or_else(|| panic!("missing HTTP denial"));
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "one transport denial");
        let debug = format!("{error:?}");
        for (name, value) in sent {
            let values = requests[0]
                .headers
                .get_all(*name)
                .iter()
                .map(reqwest::header::HeaderValue::as_bytes)
                .collect::<Vec<_>>();
            assert_eq!(values, [value.as_bytes()], "effective {name}");
            assert!(!debug.contains(value), "transport Debug exposed {name}");
        }
        assert!(!debug.contains(absent), "transport Debug exposed a prefix");
        let SendError::Provider(http) = error else {
            panic!("expected status error")
        };
        assert_eq!(http.status, Some(400), "transport status");
        let body = http
            .body
            .as_deref()
            .unwrap_or_else(|| panic!("missing public display body"));
        assert!(!body.contains(absent), "public body exposed a prefix");
        assert_eq!(http.message, format!("400: {body}"), "transport display");
        http.message
    }

    #[tokio::test]
    async fn transport_masks_only_the_last_header_value() {
        let headers = [("api-key", "oldValue"), ("Api-Key", "newValue")];
        for (body, expected) in [
            ("oldValue denied", "400: oldValue denied"),
            ("oldValue newValue", "400: oldValue <redacted>"),
        ] {
            assert_eq!(
                transport_denial(&headers, &[("api-key", "newValue")], body, "newValue").await,
                expected,
                "superseded credential"
            );
        }
    }

    async fn pi_bytes(key: &str, bytes: &[u8], echo: &str, marker: &str) {
        let server = MockServer::start().await;
        let (model, context) =
            local_fixture(&server, &vector("vectors/ai/pi-messages-stream.json"));
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let mut opts = StreamOptions::default();
        opts.api_key = Some(key.to_owned().into());
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_bytes(echo.as_bytes()))
            .mount(&server)
            .await;
        let result = observe(
            api.stream(&model, normalize_context(&context), opts),
            marker,
            StopReason::Error,
        )
        .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "pi denial");
        assert_eq!(
            requests[0].headers["authorization"].as_bytes(),
            [b"Bearer ".as_slice(), bytes].concat(),
            "pi ByteString on wire"
        );
        assert_eq!(
            result.error_message.as_deref(),
            Some("400 Bad Request: <redacted>"),
            "pi byte echo"
        );
        assert_eq!(
            json!(result)["diagnostics"][0]["details"]["body"],
            "<redacted>",
            "pi byte diagnostic"
        );
    }

    #[tokio::test]
    async fn pi_masks_captured_bytes_and_original_spelling() {
        let wire = "wireMarkerétail";
        let key: String = wire.bytes().map(char::from).collect();
        for echo in [wire, key.as_str()] {
            pi_bytes(&key, wire.as_bytes(), echo, "wireMarker").await;
        }
    }

    #[tokio::test]
    async fn pi_masks_js_trimmed_bearer() {
        pi_bytes(
            "trimmedMarker\u{a0}",
            b"trimmedMarker\xa0",
            "trimmedMarker",
            "trimmedMarker",
        )
        .await;
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_retention_hint_uses_original_rendering() {
        use ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi;

        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/bedrock-stream.json");
        let phrase = "example data retention mode";
        let hint = " See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html for supported data retention modes.";
        for end in [phrase.len(), 4000, 4001] {
            let pad = "a".repeat(end - phrase.len());
            let raw = format!("{pad}{phrase} unavailable");
            for key in ["unrelatedKey", phrase] {
                let server = MockServer::start().await;
                let (model, context) = local_fixture(&server, &fixture);
                let mut opts = StreamOptions::default();
                opts.api_key = Some("unrelatedBearer".into());
                opts.headers = json!({"x-goog-api-key":key}).as_object().cloned();
                Mock::given(method("POST"))
                    .respond_with(ResponseTemplate::new(403).set_body_string(&raw))
                    .mount(&server)
                    .await;
                let result = observe(
                    api.stream(&model, normalize_context(&context), opts),
                    key,
                    StopReason::Error,
                )
                .await;
                let requests = captured(&server).await;
                assert_eq!(requests.len(), 1, "Bedrock denial");
                assert_eq!(
                    requests[0].headers["x-goog-api-key"], key,
                    "Bedrock effective key"
                );
                let text = result
                    .error_message
                    .unwrap_or_else(|| panic!("missing Bedrock error"));
                assert_eq!(
                    text.matches(hint).count(),
                    usize::from(end <= 4000),
                    "original phrase ends at {end}, key={key}"
                );
                if key == phrase {
                    assert!(
                        text.starts_with(&format!("403: {pad}<redacted> unavailable")),
                        "masked Bedrock body"
                    );
                }
            }
        }
    }

    pub(super) async fn overlaps(head: &str, tail: &str) {
        for (escape, decoded, edge) in [
            (r"\n", "\n", ""),
            ("-", "-", ""),
            ("é", "é", ""),
            (r"\t", "\t", "\u{a0}"),
        ] {
            let token = format!("{head}{escape}{tail}{edge}");
            let echo = format!("{head}{decoded}{tail}");
            let headers = [("Api-Key", token.as_str()), ("X-Api-Key", tail)];
            let units = echo.encode_utf16().count();
            for offset in 0..=units + 2 {
                let body =
                    |limit: usize| format!("{}{echo} denied", "a".repeat(limit + 1 - offset));
                let message = transport_denial(&headers, &headers, &body(4000), &head[..5]).await;
                assert_eq!(
                    message, "400: <redacted>",
                    "overlap at offset {offset}, spelling {escape:?}"
                );
                let pi = pi_overlap_denial(&token, tail, &body(8192), &head[..5]).await;
                assert_eq!(
                    pi["body"], "<redacted>",
                    "pi overlap at offset {offset}, spelling {escape:?}"
                );
            }
            let clean = format!("{head}{decoded}unrelated");
            assert_eq!(
                transport_denial(&headers, &headers, &clean, tail).await,
                format!("400: {clean}"),
                "clean near match"
            );
        }
        let token = format!(r"{head}\n{tail}");
        let raw = format!(
            r#"{{"error":{{"message":"before {token} after","{token}":"{token}","safe":1}}}}"#
        );
        let details = pi_overlap_denial(&token, tail, &raw, &head[..5]).await;
        assert_eq!(
            details["error"],
            json!({"message":"<redacted>","<redacted>":"<redacted>","safe":1}),
            "overlapping key and values"
        );
    }

    #[tokio::test]
    async fn decoded_overlaps_precede_compaction() {
        let token = r"exampleProbePrefix\nsharedTail";
        let headers = [("Api-Key", token), ("X-Api-Key", "sharedTail")];
        let raw = format!(r#"{{ "message": "before {token} after", "safe": 1 }}"#);
        let result = transport_denial(&headers, &headers, &raw, "exampleProbePrefix").await;
        assert_eq!(
            result, r#"400: {"message":"<redacted>","safe":1}"#,
            "whole decoded field"
        );
    }

    async fn pi_overlap_denial(token: &str, tail: &str, raw: &str, absent: &str) -> Value {
        let server = MockServer::start().await;
        let (model, context) =
            local_fixture(&server, &vector("vectors/ai/pi-messages-stream.json"));
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let mut opts = StreamOptions::default();
        opts.api_key = Some(token.bytes().map(char::from).collect::<String>().into());
        opts.headers = json!({"X-Api-Key":tail}).as_object().cloned();
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(raw, "application/json"))
            .mount(&server)
            .await;
        let result = observe(
            api.stream(&model, normalize_context(&context), opts),
            absent,
            StopReason::Error,
        )
        .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "one pi overlap denial");
        assert_eq!(
            requests[0].headers["authorization"].as_bytes(),
            format!("Bearer {token}").as_bytes(),
            "pi long key"
        );
        assert_eq!(requests[0].headers["x-api-key"], tail, "pi short key");
        json!(result)["diagnostics"][0]["details"].take()
    }

    async fn decoded_transport_body(marker: &str) {
        let token = format!(r"{marker}\nTail");
        let raw = format!("{marker}\nTail");
        for (key, absent, expected) in [
            ("unrelatedKey", "unrelatedKey", raw.as_str()),
            (token.as_str(), marker, "<redacted>"),
        ] {
            let headers = [("Api-Key", key)];
            assert_eq!(
                transport_denial(&headers, &headers, &raw, absent).await,
                format!("400: {expected}"),
                "public transport message"
            );
        }
    }

    /// parity: AI-API-MISTRAL
    async fn decoded_cuts(marker: &str) {
        use ovo_ai::api::mistral_conversations::MistralConversationsApi;

        let client = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let mistral = MistralConversationsApi::new(Arc::clone(&client));
        let pi = PiMessagesApi::new(client, Arc::new(MapEnv::new([])));
        let mistral_fixture = vector("vectors/ai/mistral-stream.json");
        let pi_fixture = vector("vectors/ai/pi-messages-stream.json");
        let token = format!(r"{marker}\nTail");
        // Place the decoded newline immediately beyond each UTF-16 cut.
        let short = format!("{}{marker}", "a".repeat(4000 - marker.len()));
        let long = format!("{}{marker}", "a".repeat(8192 - marker.len()));
        let denial = |prefix: &str| {
            ResponseTemplate::new(400).set_body_raw(format!("{prefix}\nTail"), "text/plain")
        };
        let other = "unrelatedBearer";
        for (bearer, absent, detail, body, suffix) in [
            (
                other,
                other,
                format!("{short}... [truncated 5 chars]"),
                format!("{long}…"),
                format!("{long}\nTail"),
            ),
            (
                token.as_str(),
                marker,
                "<redacted>".into(),
                "<redacted>".into(),
                "<redacted>".into(),
            ),
        ] {
            let mistral_error =
                bearer_failure(&mistral, &mistral_fixture, denial(&short), bearer, absent).await;
            assert_eq!(
                mistral_error.error_message,
                Some(format!("Mistral API error (400): {detail}")),
                "Mistral display before the 4,000-unit cut"
            );
            let pi_error = bearer_failure(&pi, &pi_fixture, denial(&long), bearer, absent).await;
            assert_eq!(
                pi_error.error_message,
                Some(format!("400 Bad Request: {suffix}")),
                "pi untruncated error message"
            );
            let details = &json!(pi_error)["diagnostics"][0]["details"];
            assert_eq!(details["status"], 400, "pi denial status");
            assert_eq!(
                details["body"], body,
                "pi display before the 8,192-unit cut"
            );
        }
    }

    async fn decoded_echoes(marker: &str) {
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;

        let client = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let responses = OpenAiResponsesApi::new(Arc::clone(&client));
        let pi = PiMessagesApi::new(client, Arc::new(MapEnv::new([])));
        let openai_fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let pi_fixture = &vector("vectors/ai/pi-messages-stream.json");
        let usage = json!(ovo_ai::types::usage::Usage::default());
        let (head, tail) = marker.split_at(9);
        for (wire, escape, decoded) in [
            (r"\n", r"\n", '\n'),
            (r"\r", r"\r", '\r'),
            (r"\t", r"\t", '\t'),
            (r"\u001b", r"\u001b", '\u{1b}'),
            (r"\u001b", r"\u{1b}", '\u{1b}'),
        ] {
            let token = format!("{head}{escape}{tail}");
            let raw = format!("before {head}{wire}{tail} after");
            let clean = format!("before {head}{decoded}{tail} after");
            let other = "unrelatedBearer";
            for (bearer, absent, expected) in [
                (other, other, clean.as_str()),
                (token.as_str(), head, "<redacted>"),
            ] {
                let event = format!(r#"{{"error":{{"message":"{raw}"}}}}"#);
                let sse = ResponseTemplate::new(200)
                    .set_body_raw(format!("data: {event}\n\n"), "text/event-stream");
                let failed = bearer_failure(&responses, openai_fixture, sse, bearer, absent).await;
                assert_eq!(
                    failed.error_message.as_deref(),
                    Some(expected),
                    "Responses SSE message for {escape}"
                );

                let body = format!(
                    r#"{{"error":{{"message":"{raw}","nested":[{{"{raw}":"{raw}","safe":42}}],"code":"perm"}}}}"#
                );
                let http = ResponseTemplate::new(400).set_body_raw(body, "application/json");
                let denied = bearer_failure(&pi, pi_fixture, http, bearer, absent).await;
                let message = if bearer == other {
                    format!("400 Bad Request: {clean} (perm)")
                } else {
                    String::from("<redacted>")
                };
                assert_eq!(
                    denied.error_message.as_ref(),
                    Some(&message),
                    "pi HTTP message for {escape}"
                );
                let diagnostic = &json!(denied)["diagnostics"][0];
                assert_eq!(
                    diagnostic["error"]["message"], message,
                    "pi diagnostic message for {escape}"
                );
                assert_eq!(
                    diagnostic["details"]["error"],
                    json!({
                        "message":expected,"nested":[{(expected):expected,"safe":42}],"code":"perm"
                    }),
                    "pi diagnostic keys, values and clean siblings for {escape}"
                );
                assert_eq!(
                    diagnostic["error"]["code"], "perm",
                    "pi error code must survive"
                );

                let terminal = format!(
                    r#"{{"type":"error","reason":"error","usage":{usage},"errorMessage":"denied","responseId":"{raw}","responseModel":"safe"}}"#
                );
                let events = format!("data: {{\"type\":\"start\"}}\n\ndata: {terminal}\n\n");
                let pi_sse = ResponseTemplate::new(200).set_body_raw(events, "text/event-stream");
                let result = bearer_failure(&pi, pi_fixture, pi_sse, bearer, absent).await;
                assert_eq!(
                    result.response_id.as_deref(),
                    Some(expected),
                    "pi response ID for {escape}"
                );
                assert_eq!(
                    result.response_model.as_deref(),
                    Some("safe"),
                    "pi clean response model"
                );
                assert_eq!(
                    result.error_message.as_deref(),
                    Some("denied"),
                    "pi clean terminal message"
                );
            }
        }
    }

    #[tokio::test]
    async fn masking_before_display_cuts_preserves_recovery() {
        use ovo_ai::api::mistral_conversations::MistralConversationsApi;
        use ovo_ai::api::openai_completions::OpenAiCompletionsApi;
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;

        let http = Arc::new(HttpClient::default());
        let mistral = MistralConversationsApi::new(Arc::clone(&http));
        let pi = PiMessagesApi::new(Arc::clone(&http), Arc::new(MapEnv::new([])));
        let responses = OpenAiResponsesApi::new(Arc::clone(&http));
        let completions = OpenAiCompletionsApi::new(Arc::clone(&http));
        #[cfg(feature = "bedrock")]
        let bedrock = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            http,
            Arc::new(MapEnv::new([])),
        );
        let cases: &[(&dyn ChatApi, Value, bool)] = &[
            (&mistral, vector("vectors/ai/mistral-stream.json"), false),
            (&pi, vector("vectors/ai/pi-messages-stream.json"), false),
            (
                &responses,
                vector("vectors/ai/openai-responses-stream.json")["cases"][0].take(),
                true,
            ),
            (
                &completions,
                vector("vectors/ai/openai-completions-stream.json")["cases"][0].take(),
                true,
            ),
            #[cfg(feature = "bedrock")]
            (&bedrock, vector("vectors/ai/bedrock-stream.json"), false),
        ];
        for &(api, ref fixture, structured) in cases {
            for (key, retry, overflow) in [
                ("overloaded", true, false),
                ("prompt is too long", false, true),
            ] {
                let response = if structured {
                    ResponseTemplate::new(400).set_body_json(json!({"error":{"message":key}}))
                } else {
                    ResponseTemplate::new(400).set_body_string(key)
                };
                let message = bearer_failure(api, fixture, response, key, key).await;
                assert_eq!(
                    ovo_ai::retry::is_retryable_assistant_error(&message),
                    retry,
                    "{} retry",
                    message.api
                );
                assert_eq!(
                    ovo_ai::overflow::is_context_overflow(&message, None),
                    overflow,
                    "{} overflow",
                    message.api
                );
            }
        }
    }

    async fn response_error(error: Value, marker: &str) -> String {
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;

        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let response = ResponseTemplate::new(400).set_body_json(json!({"error":error}));
        let result = bearer_failure(&api, fixture, response, marker, marker).await;
        result
            .error_message
            .unwrap_or_else(|| panic!("missing usage message"))
    }

    /// parity: AI-API-OPENAI-RESPONSES
    async fn responses_errors(marker: &str) {
        for (code, hint) in LIMITS {
            let text = response_error(json!({"message":"limit","code":code}), code).await;
            assert_eq!(
                text,
                format!(
                    r#"OpenAI API error (400): {{"message":"limit","code":"<redacted>"}}{hint}"#
                ),
                "a visible code must select exactly one hint even when masked"
            );
        }
        // JSON encoding restores the literal backslash just beyond the cut.
        let padding = "a".repeat(4000 - r#"{"message":""#.len() - marker.len());
        let error = json!({"message":format!("{padding}{marker}\nTail")});
        let text = response_error(error, &format!(r"{marker}\nTail")).await;
        assert_eq!(
            text,
            format!(r#"OpenAI API error (400): {{"message":"{padding}<redacted>"}}"#),
            "mask the serialized credential before truncation"
        );
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_masking_precedes_exception_code_splitting() {
        use ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi;
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, &vector("vectors/ai/bedrock-stream.json"));
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        for separator in [":", ",", "#"] {
            let token = format!("sampleMarkerException{separator}tailMarkerException");
            for response in [
                ResponseTemplate::new(403)
                    .insert_header("x-amzn-errortype", token.as_str())
                    .set_body_json(json!({"message":"denied"})),
                ResponseTemplate::new(403).set_body_json(json!({"message":"denied","code":token})),
            ] {
                server.reset().await;
                Mock::given(method("POST"))
                    .respond_with(response)
                    .mount(&server)
                    .await;
                let mut opts = StreamOptions::default();
                opts.api_key = Some(token.clone().into());
                let message = observe(
                    api.stream(&model, normalize_context(&context), opts),
                    "MarkerException",
                    StopReason::Error,
                )
                .await;
                let requests = captured(&server).await;
                assert_eq!(requests.len(), 1, "Bedrock denial");
                assert_eq!(
                    requests[0].headers["authorization"],
                    format!("Bearer {token}"),
                    "Bedrock bearer"
                );
                assert_eq!(
                    message.error_message.as_deref(),
                    Some("<redacted>: denied"),
                    "masked code"
                );
                assert_eq!(
                    json!(message)["diagnostics"][0]["details"]["errorCode"],
                    "<redacted>",
                    "exception classification"
                );
            }
        }
    }

    #[tokio::test]
    async fn anthropic_keeps_transformation_fields_and_masks_their_contents() {
        use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, &vector("vectors/ai/anthropic-stream.json"));
        let first = json!({"type":"message_start","message":{"input_transformations":[{"path":"safe"},{"path":{"path":"path"}}]}});
        let delta = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}});
        let events = format!(
            "event: message_start\ndata: {first}\n\nevent: message_delta\ndata: {delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
            .mount(&server)
            .await;
        let mut opts = StreamOptions::default();
        opts.api_key = Some("path".to_owned().into());
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let result = api
            .stream(&model, normalize_context(&context), opts)
            .result()
            .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "transformation request");
        assert_eq!(
            requests[0].headers["x-api-key"], "path",
            "credential collides with local key"
        );
        assert_eq!(
            result.stop_reason,
            StopReason::Stop,
            "transformation stream"
        );
        assert_eq!(
            json!(result)["diagnostics"][0]["details"]["transformations"],
            json!([{"path":"safe"},{"path":{"<redacted>":"<redacted>"}}]),
            "only provider-owned keys change"
        );
    }

    /// parity: AI-API-OPENAI-COMPLETIONS-STREAM
    #[tokio::test]
    async fn completions_append_distinct_stream_detail_once() {
        use ovo_ai::api::openai_completions::OpenAiCompletionsApi;
        let server = MockServer::start().await;
        let (model, context) = local_fixture(
            &server,
            &vector("vectors/ai/openai-completions-stream.json")["cases"][0],
        );
        let api = OpenAiCompletionsApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let token = "completionMarker";
        for (detail, expected) in [(token, "<redacted>"), ("detail", "<redacted>\ndetail")] {
            server.reset().await;
            let event = json!({"error":{"message":token,"metadata":{"raw":detail}}});
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(format!("data: {event}\n\n"), "text/event-stream"),
                )
                .mount(&server)
                .await;
            let mut opts = StreamOptions::default();
            opts.api_key = Some(token.to_owned().into());
            let result = observe(
                api.stream(&model, normalize_context(&context), opts),
                token,
                StopReason::Error,
            )
            .await;
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 1, "completion SSE request");
            assert_eq!(
                requests[0].headers["authorization"],
                format!("Bearer {token}"),
                "completion bearer"
            );
            assert_eq!(
                result.error_message.as_deref(),
                Some(expected),
                "metadata containment"
            );
        }
    }

    #[tokio::test]
    async fn responses_ignore_usage_codes_outside_the_rendered_body() {
        for (code, hint) in LIMITS {
            let plain = json!({"message":"a".repeat(4100),"code":code});
            let plain_text = response_error(plain, "unrelatedMarker").await;
            assert!(
                plain_text.contains("[truncated ") && !plain_text.contains('\n'),
                "the plain cutoff must hide the code and suppress the hint"
            );

            // The ASCII prefix through the last code character counts each
            // decoded backslash twice in the original JSON body.
            let fixed = r#"{"message":"limit","padding":"","code":""#.len() + code.len();
            let boundary = [64, 512, 1024].into_iter().flat_map(|slashes| {
                (3999..=4001).map(move |end| (slashes, end - fixed - 2 * slashes))
            });
            for (slashes, fill) in std::iter::once((2048, 0)).chain(boundary) {
                let padding = format!("{}{}", "a".repeat(fill), "\\".repeat(slashes));
                let error = json!({"message":"limit","padding":padding,"code":code});
                let text = response_error(error, "unrelatedMarker").await;
                let code_end = fixed + fill + 2 * slashes;
                let expected = if code_end <= 4000 { hint } else { "" };
                let suffix = &text[text.find('\n').unwrap_or(text.len())..];
                assert_eq!(
                    suffix, expected,
                    "{slashes} backslashes, code ends at {code_end}"
                );
                if slashes == 64 {
                    assert!(text.contains("[truncated "));
                } else {
                    assert!(text.contains(&format!(r#""padding":"<redacted>","code":"{code}""#)));
                }
            }
        }
    }

    pub(super) async fn matrix(marker: &str) {
        decoded_transport_body(marker).await;
        #[cfg(feature = "bedrock")]
        decoded_bedrock_code(marker).await;
        decoded_cuts(marker).await;
        decoded_echoes(marker).await;
        pi_echo(marker).await;
        pi_credentials(marker).await;
        responses_errors(marker).await;
        limits(marker).await;
        routes(marker).await;
        strict_fallback().await;
        #[cfg(feature = "bedrock")]
        bedrock(marker).await;
    }
}

#[cfg(feature = "http")]
proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config {
        cases: 3,
        rng_seed: proptest::test_runner::RngSeed::Fixed(355),
        failure_persistence: None,
        max_shrink_iters: 0,
        ..proptest::test_runner::Config::default()
    })]
    #[test]
    fn overlapping_credentials_are_withheld(head in "[A-Z]{18}", tail in "[a-z]{10}") {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("test runtime: {error}"))
            .block_on(echoes::overlaps(&head, &tail));
    }

    #[test]
    fn provider_credential_echoes_are_redacted(marker in "echo[A-Z0-9]{10}") {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("test runtime: {error}"))
            .block_on(echoes::matrix(&marker));
    }
}
