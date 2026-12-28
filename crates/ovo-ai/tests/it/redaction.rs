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
        let server = MockServer::start().await;
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for (key, expected) in [("unrelatedKey", EFFORT), (EFFORT, "<redacted>")] {
            let (mut model, context) = local_fixture(&server, fixture);
            model
                .compat
                .get_or_insert_default()
                .insert("supportsMidConvoEffort".into(), true.into());
            model.base_url = "invalid".into();
            let mut base = StreamOptions::default();
            base.api_key = Some(key.into());
            let stream = responses_effort(model, normalize_context(&context), base);
            let result = observe(stream, key, StopReason::Error).await;
            assert_eq!(result.error_message.as_deref(), Some("Invalid URL"));
            assert_eq!(result.provider_thinking_level.as_deref(), Some(expected));
        }
        assert!(captured(&server).await.is_empty());
    }

    /// parity: AI-API-PI-MESSAGES
    async fn pi_echo(marker: &str) {
        let server = MockServer::start().await;
        let token = format!("{marker}%+~end");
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
            Some("<redacted>"),
            "withhold complete denial"
        );
        assert!(
            json!(result)["diagnostics"][0].get("details").is_none(),
            "pi denial kept details"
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
        let content = format!("{copy}-model");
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
        let content_key = content.clone();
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
        assert!(
            message["diagnostics"][0].get("details").is_none(),
            "pi abort kept details"
        );
    }

    const HEADERS: [&str; 5] = [
        "AuThOrIzAtIoN",
        "Api-Key",
        "X-Api-Key",
        "X-Goog-Api-Key",
        "Cf-Aig-Authorization",
    ];

    fn options(marker: &str) -> StreamOptions {
        let mut options = StreamOptions::default();
        options.api_key = Some(format!("{marker}default").into());
        options.max_retries = Some(0);
        options.headers = Some(
            HEADERS
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let token = format!("{marker}{i}%+~/end");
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
            let expected = if api == "bedrock-converse-stream" && i == 0 {
                format!("Bearer {marker}default")
            } else {
                format!("bEaReR {marker}{i}%+~/end")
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
            let stream = (self.stream)(options(marker));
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

    /// parity: AI-API-MISTRAL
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
            assert!(
                got["errorMessage"]
                    .as_str()
                    .is_some_and(|text| text.ends_with(": <redacted>")),
                "body cut for {api}: {got}"
            );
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
        let http = |text: &str| {
            ResponseTemplate::new(400)
                .set_body_json(json!({"error":{"message":format!("echo|{text}|{text}")}}))
        };
        let forms = route.control(marker, http("permission denied")).await;
        route_limits(&route, marker, &forms).await;
        let error = |text: &str| {
            let body = json!({"error":{"code":400,"message":text}});
            let prefix = if api == "anthropic-messages" {
                "event: error\n"
            } else {
                ""
            };
            ResponseTemplate::new(200)
                .set_body_raw(format!("{prefix}data: {body}\n\n"), "text/event-stream")
        };
        route.control(marker, error("denied")).await;
        for form in forms {
            let stream = ResponseTemplate::new(200)
                .set_body_raw(escaped(&stop(api, &form)), "text/event-stream");
            let (stopped, _) = route.invoke(marker, stream).await;
            assert_eq!(
                stopped["rawStopReason"], "<redacted>",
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
            let (got, _) = route.invoke(marker, http(&form)).await;
            let prefix = match api {
                "openai-responses" if model.provider.as_str() == "openai" => {
                    "OpenAI API error (400)".to_owned()
                }
                "openai-responses" => format!("{} API error (400)", model.provider.as_str()),
                "azure-openai-responses" => "Azure OpenAI API error (400)".to_owned(),
                "mistral-conversations" => "Mistral API error (400)".to_owned(),
                "openai-completions" => "400".to_owned(),
                _ => String::new(),
            };
            assert_eq!(
                got["errorMessage"],
                if prefix.is_empty() {
                    "<redacted>".into()
                } else {
                    format!("{prefix}: <redacted>")
                },
                "{}/{api}",
                provider.id()
            );
            let (failed, _) = route.invoke(marker, error(&form)).await;
            let expected = if api == "mistral-conversations" {
                "Invalid Mistral streaming event"
            } else {
                "<redacted>"
            };
            assert_eq!(failed["errorMessage"], expected, "{}/{api}", provider.id());
        }
    }

    const SLASH: &str = "wireProbe/tail";
    const NOTICE: &str = "response body exceeded 65536 bytes";

    async fn probe(route: &Route<'_>, key: &str, response: ResponseTemplate) -> Value {
        route.server.reset().await;
        Mock::given(method("POST"))
            .respond_with(response)
            .mount(route.server)
            .await;
        let mut opts = StreamOptions::default();
        opts.api_key = Some(key.to_owned().into());
        opts.headers = json!({"X-Api-Key":key}).as_object().cloned();
        opts.max_retries = Some(0);
        let marker = if key == SLASH {
            "wireProbe"
        } else {
            "absentMarker"
        };
        let result = observe((route.stream)(opts), marker, StopReason::Error).await;
        let requests = captured(route.server).await;
        assert_eq!(requests.len(), 1, "{}: {result:?}", route.api);
        assert_eq!(requests[0].headers["x-api-key"], key, "{}", route.api);
        json!(result)
    }

    fn escaped(text: &str) -> String {
        text.replace('/', r"\/")
    }
    fn sse(text: String) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_raw(text, "text/event-stream")
    }
    fn denial(api: &str, text: &str) -> ResponseTemplate {
        let mut body = json!({"message":text});
        if api == "pi-messages" {
            body = json!({"error":body});
        }
        ResponseTemplate::new(400).set_body_raw(escaped(&body.to_string()), "application/json")
    }
    fn deep(n: usize) -> String {
        format!("{}u0041", "\\".repeat(n))
    }
    fn pi_terminal(text: &str) -> ResponseTemplate {
        let terminal = json!({"type":"error","reason":"error","usage":ovo_ai::types::usage::Usage::default(),
            "responseId":"clean-id","errorMessage":"denied","rewrite":{"policyId":text,"policyVersion":2,"changed":true,"tokenCountChange":0,"messageCountChange":0,"systemPromptChanged":false}});
        sse(escaped(&format!(
            "data: {{\"type\":\"start\"}}\n\ndata: {terminal}\n\n"
        )))
    }
    fn stop_response(api: &str, text: &str) -> ResponseTemplate {
        match api {
            "pi-messages" => pi_terminal(text),
            #[cfg(feature = "bedrock")]
            "bedrock-converse-stream" => {
                use crate::bedrock_stream::{event_frame, message_start_frame};
                let mut bytes = message_start_frame();
                bytes.extend(event_frame(
                    "messageStop",
                    &escaped(&json!({"stopReason":text}).to_string()),
                ));
                ResponseTemplate::new(200).set_body_bytes(bytes)
            }
            _ => sse(escaped(&stop(api, text))),
        }
    }

    #[derive(Clone, Copy)]
    enum Check {
        Http,
        Stop,
        Depth,
        Overflow,
    }

    fn check_masked(got: &Value, api: &str, http: bool) {
        if !http && api == "pi-messages" {
            assert_eq!(got["errorMessage"], "denied", "independent error");
            assert_eq!(got["responseId"], "clean-id", "independent ID");
            assert!(
                got["diagnostics"][0].get("details").is_none(),
                "rewrite key"
            );
            return;
        }
        assert!(
            got["errorMessage"]
                .as_str()
                .is_some_and(|s| s.contains("<redacted>")),
            "{api}: {got}"
        );
        if !http {
            assert_eq!(got["rawStopReason"], "<redacted>", "{api}");
        }
    }

    async fn check_route(route: &Route<'_>, check: Check) {
        let api = route.api;
        match check {
            Check::Http | Check::Stop => {
                let http = matches!(check, Check::Http);
                let response = if http {
                    denial(api, SLASH)
                } else {
                    stop_response(api, SLASH)
                };
                let clean = probe(route, "unrelatedKey", response.clone()).await;
                if http {
                    let expected = if api == "mistral-conversations" {
                        escaped(SLASH)
                    } else {
                        SLASH.to_owned()
                    };
                    assert!(
                        clean["errorMessage"]
                            .as_str()
                            .is_some_and(|s| s.contains(&expected)),
                        "{api}: {clean}"
                    );
                } else if api == "pi-messages" {
                    assert_eq!(
                        clean["diagnostics"][0]["details"]["policyId"], SLASH,
                        "{api}"
                    );
                } else {
                    assert_eq!(clean["rawStopReason"], SLASH, "{api}");
                }
                let got = probe(route, SLASH, response).await;
                check_masked(&got, api, http);
            }
            Check::Depth => check_depth(route).await,
            Check::Overflow => {
                let response = ResponseTemplate::new(400).set_body_string("a".repeat(65537));
                let got = probe(route, "unrelatedKey", response).await;
                assert!(
                    got["errorMessage"]
                        .as_str()
                        .is_some_and(|s| s.contains(NOTICE)),
                    "{api}: {got}"
                );
                let copy = probe(
                    route,
                    "response",
                    ResponseTemplate::new(400).set_body_string(NOTICE),
                )
                .await;
                assert!(
                    !copy.to_string().contains(NOTICE),
                    "{api} provider copy of notice: {copy}"
                );
            }
        }
    }

    async fn check_depth(route: &Route<'_>) {
        let api = route.api;
        for n in [128, 256] {
            let value = deep(n);
            let want = if n == 128 {
                value.as_str()
            } else {
                "<redacted>"
            };
            let response = if api == "mistral-conversations" {
                ResponseTemplate::new(400).set_body_string(&value)
            } else {
                denial(api, &value)
            };
            let http = probe(route, "unrelatedKey", response).await;
            let error = http["errorMessage"].as_str().unwrap_or_default();
            let quoted = matches!(
                api,
                "openai-completions"
                    | "openai-responses"
                    | "azure-openai-responses"
                    | "google-generative-ai"
                    | "google-vertex"
            );
            let expected = if quoted { "<redacted>" } else { want };
            assert!(
                error.contains(expected) && (expected == value || !error.contains(&value)),
                "{api} HTTP {n}: {http}"
            );
            let stream = probe(route, "unrelatedKey", stop_response(api, &value)).await;
            let actual = if api == "pi-messages" {
                &stream["diagnostics"][0]["details"]["policyId"]
            } else {
                &stream["rawStopReason"]
            };
            assert_eq!(actual, want, "{api} stream {n}");
            if api != "pi-messages" {
                assert!(
                    stream["errorMessage"]
                        .as_str()
                        .is_some_and(|s| s.contains(want)),
                    "{api} stream {n}: {stream}"
                );
            }
        }
    }

    async fn all_families(check: Check) {
        let server = MockServer::start().await;
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::new([]));
        let files: Arc<dyn ovo_ai::auth::file_read::FileRead> =
            Arc::new(ovo_ai::auth::file_read::NoFileRead);
        let context = serde_json::from_value(
            json!({"messages":[{"role":"user","content":"hi","timestamp":0}]}),
        )
        .unwrap_or_else(|e| panic!("context: {e}"));
        let mut seen = std::collections::HashSet::new();
        for provider in ovo_ai::providers::builtin_providers(&http, &env, &files)
            .unwrap_or_else(|e| panic!("providers: {e}"))
        {
            for mut model in provider.get_models().iter().cloned() {
                if seen.insert(model.api.clone()) {
                    model.base_url = server.uri();
                    check_route(
                        &Route {
                            server: &server,
                            api: model.api.as_str(),
                            stream: &|opts| {
                                provider.stream(&model, normalize_context(&context), opts)
                            },
                        },
                        check,
                    )
                    .await;
                }
            }
        }
        assert_eq!(seen.len(), 7, "catalog API families: {seen:?}");
        let pi = PiMessagesApi::new(Arc::clone(&http), Arc::clone(&env));
        let (pi_model, pi_context) =
            local_fixture(&server, &vector("vectors/ai/pi-messages-stream.json"));
        check_route(
            &Route {
                server: &server,
                api: "pi-messages",
                stream: &|opts| pi.stream(&pi_model, normalize_context(&pi_context), opts),
            },
            check,
        )
        .await;
        #[cfg(feature = "bedrock")]
        {
            let bedrock =
                ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(http, env);
            let (model, bedrock_context) =
                local_fixture(&server, &vector("vectors/ai/bedrock-stream.json"));
            check_route(
                &Route {
                    server: &server,
                    api: "bedrock-converse-stream",
                    stream: &|opts| {
                        bedrock.stream(&model, normalize_context(&bedrock_context), opts)
                    },
                },
                check,
            )
            .await;
        }
    }
    #[tokio::test]
    async fn decoded_http_echoes() {
        all_families(Check::Http).await;
    }
    #[tokio::test]
    async fn decoded_stop_echoes() {
        all_families(Check::Stop).await;
    }
    #[tokio::test]
    async fn depth_on_decoded_fields() {
        all_families(Check::Depth).await;
    }
    #[tokio::test]
    async fn overflow_replaces_the_entire_body() {
        all_families(Check::Overflow).await;
    }

    #[tokio::test]
    async fn responses_envelope_is_not_provider_text() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let event = json!({"type":"response.incomplete","response":{"id":"clean-id","status":"incomplete","incomplete_details":{"reason":"other"}}});
        let got = bearer_failure(
            &api,
            fixture,
            sse(format!("data: {event}\n\n")),
            "response",
            "absentMarker",
        )
        .await;
        assert_eq!(got.response_id.as_deref(), Some("clean-id"));
        assert_eq!(got.raw_stop_reason.as_deref(), Some("incomplete.other"));
        assert_eq!(
            got.error_message.as_deref(),
            Some("Response incomplete: other")
        );
    }
    #[tokio::test]
    async fn pi_diagnostic_key_does_not_hide_clean_message() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        let got = bearer_failure(
            &api,
            &fixture,
            pi_terminal("clean"),
            "responseId",
            "absentMarker",
        )
        .await;
        assert_eq!(got.response_id.as_deref(), Some("clean-id"));
        assert_eq!(got.error_message.as_deref(), Some("denied"));
        assert_eq!(json!(got)["diagnostics"][0]["details"]["policyId"], "clean");
        for key in ["responseId", SLASH] {
            let raw = escaped(
                &json!({"error":{"message":"denied","nested":[{(key):"clean"}]}}).to_string(),
            );
            let masked = bearer_failure(
                &api,
                &fixture,
                ResponseTemplate::new(400).set_body_string(raw),
                key,
                "absentMarker",
            )
            .await;
            assert_eq!(
                masked.error_message.as_deref(),
                Some("400 Bad Request: denied")
            );
            assert!(json!(masked)["diagnostics"][0].get("details").is_none());
        }
    }
    #[tokio::test]
    async fn pi_rewrite_and_raw_fallback_have_depth_limits() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        for n in [128, 256] {
            let value = deep(n);
            let got = bearer_failure(
                &api,
                &fixture,
                pi_terminal(&value),
                "unrelatedKey",
                "absentMarker",
            )
            .await;
            assert_eq!(
                json!(got)["diagnostics"][0]["details"]["policyId"],
                if n == 128 { &value } else { "<redacted>" }
            );
            let raw = format!(r#"{{"error":{{"other":"{value}"}}}}"#);
            let fallback = bearer_failure(
                &api,
                &fixture,
                ResponseTemplate::new(400).set_body_string(&raw),
                "unrelatedKey",
                "absentMarker",
            )
            .await;
            assert_eq!(
                fallback.error_message,
                Some(if n == 128 {
                    format!("400 Bad Request: {raw}")
                } else {
                    "<redacted>".into()
                })
            );
        }
    }
    async fn mistral_writes(name: &str, first: &str, last: Value, post: bool) {
        let server = MockServer::start().await;
        let (mut model, context) =
            local_fixture(&server, &vector("vectors/ai/mistral-stream.json"));
        if !last.is_null() {
            model.headers = json!({(name):first}).as_object().cloned();
        }
        let api = ovo_ai::api::mistral_conversations::MistralConversationsApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let mut opts = StreamOptions::default();
        opts.api_key = Some("unrelatedKey".into());
        opts.headers = json!({(name.to_lowercase()):last}).as_object().cloned();
        let result = api
            .stream(&model, normalize_context(&context), opts)
            .result()
            .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), usize::from(post), "{name}: {result:?}");
        if post {
            assert_eq!(requests[0].headers[name], "validKey", "effective {name}");
        } else {
            assert_eq!(result.stop_reason, StopReason::Error, "invalid {name}");
        }
    }
    #[tokio::test]
    async fn mistral_checks_deletes() {
        mistral_writes("bad name", "ignored", Value::Null, false).await;
    }
    #[tokio::test]
    async fn mistral_checks_superseded_writes() {
        mistral_writes("X-Test", "bad\nvalue", json!("ok"), false).await;
    }
    #[tokio::test]
    async fn mistral_allows_superseded_credentials() {
        mistral_writes("X-Api-Key", "bad\nvalue", json!("validKey"), true).await;
    }

    async fn routes(marker: &str) {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let env: Arc<dyn ovo_ai::auth::env::Env> = Arc::new(MapEnv::new([]));
        let files: Arc<dyn ovo_ai::auth::file_read::FileRead> =
            Arc::new(ovo_ai::auth::file_read::NoFileRead);
        let server = MockServer::start().await;
        for provider in ovo_ai::providers::builtin_providers(&http, &env, &files)
            .unwrap_or_else(|error| panic!("providers: {error}"))
        {
            let models = provider.get_models();
            let mut seen = std::collections::HashSet::new();
            for model in models.iter() {
                if seen.insert(model.api.clone()) {
                    let mut local = model.clone();
                    local.base_url = server.uri();
                    route(&server, &provider, &local, marker).await;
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
                        route(&server, &provider, &local, marker).await;
                    }
                }
            }
        }
    }

    /// parity: AI-API-ANTHROPIC
    async fn strict_fallback() {
        use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
        let server = MockServer::start().await;
        let phrase = "strictMarker";
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(
                json!({"error":{"type":"invalid_request_error","message":format!("Too many strict tools (42) {phrase}" )}}),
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
        assert_eq!(
            diagnostics[0]
                .error
                .as_ref()
                .map(|info| info.message.as_str()),
            Some("<redacted>"),
            "strict fallback message"
        );
        assert!(
            diagnostics[0].details.is_none(),
            "strict fallback kept details"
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
        let prefix = format!("😀{}", "a".repeat(8184));
        for form in forms {
            let cut = ResponseTemplate::new(400).set_body_string(format!("{prefix}{form}tail"));
            for response in [http(&form), failed(&form), cut] {
                let (got, _) = route.invoke(marker, response).await;
                assert_eq!(got["errorMessage"], "<redacted>", "pi independent echo");
                assert!(
                    got["diagnostics"][0].get("details").is_none(),
                    "pi kept provider details"
                );
            }
        }
    }

    #[cfg(feature = "bedrock")]
    fn bedrock_responses(text: &str) -> [ResponseTemplate; 3] {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};

        use crate::bedrock_stream::{event_frame, message_start_frame};

        let exception = Message::new(escaped(&json!({"message":text}).to_string()).into_bytes())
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
            &escaped(&json!({"stopReason":text}).to_string()),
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
        for clean in bedrock_responses("denied") {
            route.control(marker, clean).await;
        }
        for form in forms {
            let (got, _) = route.invoke(marker, cut(&form)).await;
            assert_eq!(
                got["errorMessage"], "403: <redacted>",
                "Bedrock independent cut"
            );
            for (index, response) in bedrock_responses(&form).into_iter().enumerate() {
                let (message, _) = route.invoke(marker, response).await;
                assert_eq!(
                    message["errorMessage"], "<redacted>",
                    "Bedrock independent echo"
                );
                assert!(
                    message["diagnostics"][0].get("details").is_none(),
                    "Bedrock kept details"
                );
                if index == 2 {
                    assert_eq!(message["rawStopReason"], "<redacted>", "Bedrock stop");
                }
            }
        }
    }

    fn check_pi_limit(result: &AssistantMessage, display: &str) {
        let details = &json!(result)["diagnostics"][0]["details"];
        if display == "<redacted>" {
            assert_eq!(
                result.error_message.as_deref(),
                Some(display),
                "withhold entire pi error"
            );
            assert!(details.is_null(), "pi retained body after a match");
        } else {
            assert_eq!(
                result.error_message,
                Some(format!("400 Bad Request: {display}")),
                "pi error"
            );
            assert_eq!(details["body"], display, "pi clean body");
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
        let wire_marker = marker.replace("echo", "wire");
        let wire_token = format!("{wire_marker}+Tail");
        let over = "response body exceeded 65536 bytes";
        let clean = r#"{  "clean" : [ "unchanged\n" ] }"#;
        for (raw, display) in [
            (format!("{}{marker}tail", prefix(3994)), "<redacted>"),
            (format!("{}{marker}tail", prefix(8186)), "<redacted>"),
            (clean.to_owned(), clean),
            (
                format!(r#"{{  "{marker}" : [ "{marker}" ] }}"#),
                "<redacted>",
            ),
            (
                format!(r#"{{ "message": "{wire_token}", "other": "{marker}" }}"#),
                "<redacted>",
            ),
            (
                format!("{}{marker}", "a".repeat(65537 - marker.len())),
                over,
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
            assert_eq!(
                http.body.as_deref(),
                Some(if raw.len() > 65536 {
                    over
                } else {
                    raw.as_str()
                }),
                "raw body retained only through the cap"
            );
            let mut options = StreamOptions::default();
            options.api_key = Some(marker.to_owned().into());
            let result = observe(
                api.stream(&model, normalize_context(&context), options),
                marker,
                StopReason::Error,
            )
            .await;
            check_pi_limit(&result, display);
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 2, "one HTTP request and one pi request");
            assert_eq!(requests[0].headers["x-api-key"], marker, "HTTP key on wire");
            assert_eq!(
                requests[0].headers["api-key"], wire_token,
                "second key on wire"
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
        assert_eq!(http.body.as_deref(), Some(raw), "SDK body");
        http.message
    }

    #[tokio::test]
    async fn mixed_echoes_are_withheld() {
        let key = r"exampleProbePrefix+sharedTail";
        let headers = [("Api-Key", key)];
        let raw = format!("before {key} and exampleProbePrefix%2BsharedTail after");
        assert_eq!(
            transport_denial(&headers, &headers, &raw, "exampleProbePrefix").await,
            "400: <redacted>"
        );
    }

    #[tokio::test]
    async fn nested_bearer_is_independent_of_header_order() {
        let mut messages = Vec::new();
        for (a, b) in [
            ("Bearer sharedKey", "sharedKey"),
            ("sharedKey", "Bearer sharedKey"),
        ] {
            let headers = [("Authorization", a), ("X-Api-Key", b)];
            messages.push(
                transport_denial(
                    &headers,
                    &headers,
                    "before Bearer sharedKey after",
                    "sharedKey",
                )
                .await,
            );
        }
        assert_eq!(messages, ["400: <redacted>"; 2]);
    }

    #[tokio::test]
    async fn transport_masks_only_the_last_header_value() {
        let headers = [("api-key", "oldValue"), ("Api-Key", "newValue")];
        for (body, expected) in [
            ("oldValue denied", "400: oldValue denied"),
            ("oldValue newValue", "400: <redacted>"),
        ] {
            assert_eq!(
                transport_denial(&headers, &[("api-key", "newValue")], body, "newValue").await,
                expected,
                "superseded credential"
            );
        }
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
        let phrase = "retentionMarker data retention mode";
        let hint = " See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html for supported data retention modes.";
        let deep = format!("{}u0041", "\\".repeat(256));
        for (end, suffix) in [(phrase.len(), ""), (4000, ""), (4001, ""), (4000, &deep)] {
            let pad = "a".repeat(end - phrase.len());
            let raw = format!("{pad}{phrase} unavailable{suffix}");
            for key in ["unrelatedKey", "retentionMarker"] {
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
                    "absentMarker",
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
                if key == "retentionMarker" || !suffix.is_empty() {
                    assert!(
                        text == format!("403: <redacted>{}", if end <= 4000 { hint } else { "" }),
                        "masked Bedrock body"
                    );
                }
            }
        }
    }

    async fn cuts(head: &str, tail: &str) {
        let token = format!("{head}+%{tail}");
        let encoded: String = url::form_urlencoded::byte_serialize(token.as_bytes()).collect();
        let bearer = format!("Bearer {token}");
        let headers = [("Authorization", bearer.as_str()), ("X-Api-Key", tail)];
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        for spelling in [&token, &encoded] {
            let clean = format!("before {spelling} after");
            let unrelated = [("Authorization", "Bearer unrelatedKey")];
            assert_eq!(
                transport_denial(&unrelated, &unrelated, &clean, "unrelatedKey").await,
                format!("400: {clean}"),
                "clean control"
            );
            for offset in 0..=spelling.len() + 2 {
                let body =
                    |limit: usize| format!("😀{}{spelling} denied", "a".repeat(limit - 1 - offset));
                for active in [&headers[..1], &headers[..]] {
                    assert_eq!(
                        transport_denial(active, active, &body(4000), &head[..5]).await,
                        "400: <redacted>",
                        "transport cut {offset}"
                    );
                }
                let response = ResponseTemplate::new(400).set_body_string(body(8192));
                let msg = bearer_failure(&api, &fixture, response, &token, &head[..5]).await;
                assert_eq!(
                    msg.error_message.as_deref(),
                    Some("<redacted>"),
                    "pi cut {offset}"
                );
                assert!(
                    json!(msg)["diagnostics"][0].get("details").is_none(),
                    "pi details at cut {offset}"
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
                format!("OpenAI API error (400): <redacted>{hint}"),
                "a visible code must select exactly one hint even when masked"
            );
        }
        // Only the prefix of this token fits inside the display limit.
        let padding = "a".repeat(4000 - r#"{"message":""#.len() - marker.len());
        let error = json!({"message":format!("{padding}{marker}+Tail")});
        let text = response_error(error, &format!("{marker}+Tail")).await;
        assert_eq!(
            text, "OpenAI API error (400): <redacted>",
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
                    json!(message)["diagnostics"][0]["details"],
                    json!({"status":403}),
                    "independent status"
                );
            }
        }
    }

    #[tokio::test]
    async fn anthropic_withholds_matching_transformation_details() {
        use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, &vector("vectors/ai/anthropic-stream.json"));
        let first = json!({"type":"message_start","message":{"input_transformations":[{"path":"safe"},{"path":{"markerPath":"safe"}}]}});
        let delta = json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}});
        let events = format!(
            "event: message_start\ndata: {first}\n\nevent: message_delta\ndata: {delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
            .mount(&server)
            .await;
        let mut opts = StreamOptions::default();
        opts.api_key = Some("markerPath".to_owned().into());
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let result = api
            .stream(&model, normalize_context(&context), opts)
            .result()
            .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "transformation request");
        assert_eq!(
            requests[0].headers["x-api-key"], "markerPath",
            "credential in a nested key"
        );
        assert_eq!(
            result.stop_reason,
            StopReason::Stop,
            "transformation stream"
        );
        assert_eq!(
            json!(result)["diagnostics"][0]["details"],
            Value::Null,
            "no sibling details after a match"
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
        for (message, detail, expected) in [
            (token, token, "<redacted>"),
            (token, "detail", "<redacted>"),
            ("denied", token, "<redacted>"),
            ("denied", "detail", "denied\ndetail"),
        ] {
            server.reset().await;
            let event = json!({"error":{"message":message,"metadata":{"raw":detail}}});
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
    async fn responses_check_the_message_including_guidance() {
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let (code, _) = LIMITS[0];
        for event in [
            json!({"error":{"message":code,"other":"safe"}}),
            json!({"type":"response.failed","response":{"error":{"message":code,"code":"safe"}}}),
        ] {
            let sse = ResponseTemplate::new(200)
                .set_body_raw(format!("data: {event}\n\n"), "text/event-stream");
            let result = bearer_failure(&api, fixture, sse, code, code).await;
            assert_eq!(
                result.error_message,
                Some("<redacted>".into()),
                "the entire SSE message is withheld"
            );
        }
    }

    async fn invalid_credential(api: &impl ChatApi, fixture: &Value, key: &str) {
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, fixture);
        let mut opts = StreamOptions::default();
        opts.api_key = Some(key.to_owned().into());
        let result = observe(
            api.stream(&model, normalize_context(&context), opts),
            "wireMarker",
            StopReason::Error,
        )
        .await;
        assert!(
            captured(&server).await.is_empty(),
            "invalid credential reached the server"
        );
        assert_eq!(
            result.error_message.as_deref(),
            Some(
                "invalid request header value: credentials require visible ASCII without double quotes or backslashes"
            ),
            "configuration rejection"
        );
    }

    #[tokio::test]
    async fn pi_rejects_non_ascii_before_post() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        invalid_credential(
            &api,
            &vector("vectors/ai/pi-messages-stream.json"),
            "wireMarkerÃ",
        )
        .await;
    }

    #[tokio::test]
    async fn mistral_rejects_credentials_before_fetch_conversion() {
        let api = ovo_ai::api::mistral_conversations::MistralConversationsApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        invalid_credential(
            &api,
            &vector("vectors/ai/mistral-stream.json"),
            "wireMarker猫",
        )
        .await;
    }

    #[tokio::test]
    async fn transport_checks_only_effective_credentials() {
        use ovo_ai::http::client::{RequestPolicy, SendError};
        let server = MockServer::start().await;
        let http = HttpClient::new(HttpClientConfig::default());
        for name in HEADERS {
            let error = http
                .post_json(
                    &server.uri(),
                    &bytes::Bytes::new(),
                    &[(name, "wireMarker\"tail")],
                    &RequestPolicy::default(),
                    &tokio_util::sync::CancellationToken::new(),
                    &|| 0.5,
                )
                .await
                .err();
            assert!(
                matches!(error, Some(SendError::InvalidCredential)),
                "{name}: {error:?}"
            );
        }
        assert!(
            captured(&server).await.is_empty(),
            "credential validation must precede I/O"
        );
        let headers = [("API-Key", "bad value"), ("api-key", " \tvalidKey\u{a0}")];
        assert_eq!(
            transport_denial(
                &headers,
                &[("api-key", "validKey")],
                "validKey denied",
                "validKey"
            )
            .await,
            "400: <redacted>"
        );
    }

    #[tokio::test]
    async fn responses_rejects_escaped_key_before_post() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for key in [
            r"wireMarker\u0061tail",
            "wireMarker\"tail",
            "wireMarker tail",
        ] {
            invalid_credential(&api, fixture, key).await;
        }
    }

    #[cfg(feature = "bedrock")]
    async fn bedrock_failure(stop: &str, id: &str) {
        use crate::bedrock_stream::{event_frame, message_start_frame};
        let api = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let mut bytes = message_start_frame();
        bytes.extend(event_frame(
            "messageStop",
            &json!({"stopReason":stop}).to_string(),
        ));
        let response = ResponseTemplate::new(200)
            .set_body_bytes(bytes)
            .insert_header("x-amzn-requestid", id);
        let result = bearer_failure(
            &api,
            &vector("vectors/ai/bedrock-stream.json"),
            response,
            "wireMarker",
            "wireMarker",
        )
        .await;
        let details = &json!(result)["diagnostics"][0]["details"];
        if id == "wireMarker" {
            assert_eq!(result.raw_stop_reason.as_deref(), Some(stop), "clean stop");
            assert_eq!(
                result.error_message,
                Some(format!("Provider stopped with: {stop}")),
                "clean failure"
            );
            assert!(details.is_null(), "echoed ID");
        } else {
            assert_eq!(
                result.raw_stop_reason.as_deref(),
                Some("<redacted>"),
                "raw stop"
            );
            assert_eq!(
                result.error_message.as_deref(),
                Some("<redacted>"),
                "stop error"
            );
            assert_eq!(details["requestId"], id, "clean ID");
        }
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_keeps_stop_with_echoed_id() {
        bedrock_failure("unknown-reason", "wireMarker").await;
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_keeps_id_with_echoed_stop() {
        bedrock_failure("wireMarker", "clean-id").await;
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn malformed_bedrock_failure_keeps_clean_request_id() {
        use crate::bedrock_stream::{event_frame, message_start_frame};
        let api = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let mut bytes = message_start_frame();
        bytes.extend(event_frame(
            "contentBlockStop",
            r#"{"contentBlockIndex":"wireMarker"}"#,
        ));
        let response = ResponseTemplate::new(200)
            .set_body_bytes(bytes)
            .insert_header("x-amzn-requestid", "clean-id");
        let result = bearer_failure(
            &api,
            &vector("vectors/ai/bedrock-stream.json"),
            response,
            "wireMarker",
            "wireMarker",
        )
        .await;
        assert_eq!(
            result.error_message.as_deref(),
            Some("<redacted>"),
            "malformed failure"
        );
        assert_eq!(
            json!(result)["diagnostics"][0]["details"]["requestId"],
            "clean-id"
        );
    }

    #[cfg(feature = "bedrock")]
    fn malformed_frame(kind: &str, payload: &str) -> ResponseTemplate {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
        let frame = Message::new(payload.as_bytes().to_vec())
            .add_header(Header::new(
                ":message-type",
                HeaderValue::String(kind.to_owned().into()),
            ))
            .add_header(Header::new(
                "other",
                HeaderValue::String("anotherHeader".into()),
            ));
        let mut bytes = Vec::new();
        write_message_to(&frame, &mut bytes).unwrap_or_else(|e| panic!("frame: {e}"));
        ResponseTemplate::new(200)
            .set_body_bytes(bytes)
            .insert_header("x-amzn-requestid", "clean-id")
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_decoder_checks_header_with_every_payload() {
        let api = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/bedrock-stream.json");
        for payload in ["", "{}"] {
            let response = malformed_frame(SLASH, payload);
            let clean = bearer_failure(
                &api,
                &fixture,
                response.clone(),
                "unrelatedKey",
                "absentMarker",
            )
            .await;
            assert!(
                clean
                    .error_message
                    .as_deref()
                    .is_some_and(|s| s.contains(SLASH)),
                "{clean:?}"
            );
            assert_eq!(
                json!(clean)["diagnostics"][0]["details"]["requestId"],
                "clean-id"
            );
            let masked = bearer_failure(&api, &fixture, response, SLASH, "wireProbe").await;
            assert_eq!(masked.error_message.as_deref(), Some("<redacted>"));
            assert_eq!(
                json!(masked)["diagnostics"][0]["details"]["requestId"],
                "clean-id"
            );
        }
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_decoder_limits_rendered_header() {
        let api = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/bedrock-stream.json");
        for payload in ["{}", ""] {
            for n in [128, 256] {
                let header = deep(n);
                let message = if n == 128 {
                    format!(
                        "Malformed Bedrock event stream: failed to unmarshall message: unrecognized `:message-type`: {header}"
                    )
                } else {
                    "<redacted>".into()
                };
                check_publication(
                    &api,
                    &fixture,
                    malformed_frame(&header, payload),
                    json!({
                        "/errorMessage":message,
                        "/diagnostics/0/details/requestId":"clean-id"
                    }),
                )
                .await;
            }
        }
    }

    #[tokio::test]
    async fn pi_checks_the_printed_index_error() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        for (event, want) in [
            (
                json!({"type":"text_delta","contentIndex":9,"delta":"clean"}),
                "Invalid contentIndex 9 in pi-messages text_delta event",
            ),
            (
                json!({"type":"text_delta","contentIndex":0}),
                "missing field `delta`",
            ),
        ] {
            for token in ["unrelatedKey", "text_delta", "contentIndex"] {
                let response = sse(format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n"));
                let got = bearer_failure(&api, &fixture, response, token, "absentMarker").await;
                assert_eq!(
                    got.error_message.as_deref(),
                    Some(if want.contains(token) {
                        "<redacted>"
                    } else {
                        want
                    }),
                    "{token}"
                );
            }
        }
        let unknown = sse(escaped(&format!("data: {}\n\n", json!({"type":SLASH}))));
        let masked = bearer_failure(&api, &fixture, unknown, SLASH, "wireProbe").await;
        assert_eq!(masked.error_message.as_deref(), Some("<redacted>"));
    }

    #[tokio::test]
    async fn pi_index_limits_the_quoted_value() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        for n in [64, 128, 256] {
            let event = json!({"type":"text_start","contentIndex":deep(n)});
            let message = if n == 64 {
                format!(
                    "Invalid contentIndex \"{}\" in pi-messages text_start event",
                    deep(128)
                )
            } else {
                "<redacted>".into()
            };
            let response = sse(format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n"));
            check_publication(&api, &fixture, response, json!({"/errorMessage":message})).await;
        }
    }

    #[tokio::test]
    async fn pi_parser_preserves_a_clean_error() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        let raw = sse(format!("data: {{\"value\":\"{SLASH}\",\n\n"));
        let clean =
            bearer_failure(&api, &fixture, raw.clone(), "unrelatedKey", "absentMarker").await;
        assert_eq!(
            clean.error_message.as_deref(),
            Some("EOF while parsing a value at line 1 column 26")
        );
        let got = bearer_failure(&api, &fixture, raw, SLASH, "wireProbe").await;
        assert_eq!(got.error_message, clean.error_message);
    }

    #[tokio::test]
    async fn responses_sdk_checks_only_rendered_fields() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for token in ["unrelatedKey", "responseId", "response", "clean-id"] {
            let data = json!({"type":"error","message":"denied","responseId":"clean-id"});
            let response = sse(format!("event: error\ndata: {data}\n\n"));
            let got = bearer_failure(&api, fixture, response, token, "absentMarker").await;
            assert_eq!(got.error_message.as_deref(), Some("denied"), "{token}");
        }
        let response = sse(escaped(&format!(
            "event: error\ndata: {}\n\n",
            json!({"message":SLASH})
        )));
        let got = bearer_failure(&api, fixture, response, SLASH, "wireProbe").await;
        assert_eq!(got.error_message.as_deref(), Some("<redacted>"));
    }

    #[tokio::test]
    async fn numeric_published_errors() {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::clone(&http));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let number = 72_193_586;
        for response in [
            sse(format!(
                "event: error\ndata: {}\n\n",
                json!({"message":number})
            )),
            sse(format!(
                "event: error\ndata: {}\n\n",
                json!({"error":{"code":number}})
            )),
            sse(format!(
                "data: {}\n\n",
                json!({"type":"error","code":"bad","message":number})
            )),
            sse(format!(
                "data: {}\n\n",
                json!({"type":"response.failed","response":{"error":{"code":number,"message":"failed"}}})
            )),
            ResponseTemplate::new(400).set_body_json(json!({"error":{"message":number}})),
        ] {
            numeric_case(&api, fixture, response, number).await;
        }
        let pi = PiMessagesApi::new(http, Arc::new(MapEnv::new([])));
        let event = json!({"type":"text_delta","contentIndex":number,"delta":"clean"});
        numeric_case(
            &pi,
            &vector("vectors/ai/pi-messages-stream.json"),
            sse(format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n")),
            number,
        )
        .await;
    }

    async fn numeric_case(
        api: &dyn ChatApi,
        fixture: &Value,
        response: ResponseTemplate,
        number: u32,
    ) {
        let key = number.to_string();
        let clean = bearer_failure(
            api,
            fixture,
            response.clone(),
            "unrelatedKey",
            "absentMarker",
        )
        .await;
        assert!(
            clean
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains(&key)),
            "{clean:?}"
        );
        let masked = bearer_failure(api, fixture, response, &key, &key).await;
        assert!(
            masked
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains("<redacted>")),
            "{masked:?}"
        );
    }

    #[tokio::test]
    async fn completions_published_errors() {
        let api = ovo_ai::api::openai_completions::OpenAiCompletionsApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-completions-stream.json")["cases"][0];
        let response = |message: Value, raw: Value| {
            sse(format!(
                "data: {}\n\n",
                json!({"error":{"message":message,"metadata":{"raw":raw}}})
            ))
        };
        for key in ["unrelatedKey", "metadata"] {
            let got = bearer_failure(
                &api,
                fixture,
                response(json!("denied"), json!("detail")),
                key,
                "absentMarker",
            )
            .await;
            assert_eq!(got.error_message.as_deref(), Some("denied\ndetail"));
        }
        let number = 72_193_586;
        for r in [
            response(json!(number), json!("detail")),
            response(json!("denied"), json!(number)),
        ] {
            numeric_case(&api, fixture, r, number).await;
        }
    }

    #[tokio::test]
    async fn sdk_depth_after_quoting() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for n in [64, 128, 256] {
            for data in [json!({"message":[deep(n)]}), json!({"code":[deep(n)]})] {
                let rendered = data.get("message").unwrap_or(&data).to_string();
                let expected = if n == 64 {
                    rendered.as_str()
                } else {
                    "<redacted>"
                };
                check_publication(
                    &api,
                    fixture,
                    sse(format!("event: error\ndata: {data}\n\n")),
                    json!({"/errorMessage":expected}),
                )
                .await;
            }
        }
    }

    async fn pi_decoder_error(started: bool, record: Value, expected: &str) {
        let pi = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let prefix = if started {
            "data: {\"type\":\"start\"}\n\n"
        } else {
            ""
        };
        check_publication(
            &pi,
            &vector("vectors/ai/pi-messages-stream.json"),
            sse(format!("{prefix}data: {record}\n\n")),
            json!({"/errorMessage":expected}),
        )
        .await;
    }

    #[tokio::test]
    async fn pi_decode_before_stream_order() {
        pi_decoder_error(
            false,
            json!({"type":"error","reason":"error","errorMessage":"denied"}),
            "missing field `usage`",
        )
        .await;
    }

    #[tokio::test]
    async fn pi_decode_before_terminal_index() {
        pi_decoder_error(
            true,
            json!({"type":"done","reason":"stop","contentIndex":0}),
            "missing field `usage`",
        )
        .await;
        let usage = ovo_ai::types::usage::Usage::default();
        pi_decoder_error(
            true,
            json!({"type":"error","reason":"error","usage":usage,"contentIndex":0,"responseId":null}),
            "invalid type: null, expected a string",
        ).await;
    }

    #[tokio::test]
    async fn pi_decode_block_fields_in_protocol_order() {
        for record in [
            json!({"type":"toolcall_start","contentIndex":0,"toolName":null}),
            json!({"toolName":null,"type":"toolcall_start","contentIndex":0}),
        ] {
            pi_decoder_error(true, record, "missing field `id`").await;
        }
        for tag in ["text_end", "thinking_end"] {
            pi_decoder_error(
                true,
                json!({"type":tag,"contentIndex":0,"contentSignature":null}),
                "missing field `content`",
            )
            .await;
        }
        pi_decoder_error(
            true,
            json!({"type":"thinking_end","redacted":null,"contentSignature":42,"content":"x"}),
            "invalid type: integer `42`, expected a string",
        )
        .await;
    }

    #[tokio::test]
    async fn pi_decode_terminal_fields_in_protocol_order() {
        pi_decoder_error(
            true,
            json!({"type":"done","usage":null}),
            "missing field `reason`",
        )
        .await;
        pi_decoder_error(
            true,
            json!({"type":"error","reason":"error","errorMessage":null,"rewrite":null,"usage":{}}),
            "missing field `input`",
        )
        .await;
        let usage = ovo_ai::types::usage::Usage::default();
        pi_decoder_error(
            true,
            json!({"type":"error","reason":"error","errorMessage":null,
                "responseModel":false,"usage":usage,"rewrite":{}}),
            "missing field `policyId`",
        )
        .await;
        for (first, second) in [
            ("responseId", "responseModel"),
            ("responseModel", "providerThinkingLevel"),
            ("providerThinkingLevel", "errorMessage"),
        ] {
            for fields in [
                json!({(first):42,(second):false}),
                json!({(second):false,(first):42}),
            ] {
                let mut record = fields;
                record["type"] = json!("error");
                record["reason"] = json!("error");
                record["usage"] = json!(usage);
                pi_decoder_error(
                    true,
                    record,
                    "invalid type: integer `42`, expected a string",
                )
                .await;
            }
        }
    }

    #[tokio::test]
    async fn pi_only_checks_the_finished_decoder_error() {
        let pi = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        for (key, event) in [
            (
                "cacheRead",
                json!({"type":"error","reason":"error","usage":{"cacheRead":0}}),
            ),
            (
                "policyId",
                json!({"type":"error","reason":"error","usage":ovo_ai::types::usage::Usage::default(),"rewrite":{"policyId":"clean"}}),
            ),
            (
                "toolCall",
                json!({"type":"toolcall_end","contentIndex":0,"toolCall":{"type":"toolCall"}}),
            ),
        ] {
            let response = sse(format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n"));
            let clean = bearer_failure(
                &pi,
                &fixture,
                response.clone(),
                "unrelatedKey",
                "absentMarker",
            )
            .await;
            let got = bearer_failure(&pi, &fixture, response, key, "absentMarker").await;
            assert!(
                clean
                    .error_message
                    .as_deref()
                    .is_some_and(|s| s.starts_with("missing field")),
                "{clean:?}"
            );
            assert_eq!(got.error_message, clean.error_message);
        }
    }

    #[cfg(feature = "bedrock")]
    #[tokio::test]
    async fn bedrock_only_checks_the_finished_decoder_error() {
        let api = ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let fixture = vector("vectors/ai/bedrock-stream.json");
        let frame = crate::bedrock_stream::event_frame(
            "metadata",
            r#"{"usage":{"cacheReadInputTokens":0,"inputTokens":"bad"}}"#,
        );
        let response = ResponseTemplate::new(200)
            .set_body_bytes(frame)
            .insert_header("x-amzn-requestid", "clean-id");
        let clean = bearer_failure(
            &api,
            &fixture,
            response.clone(),
            "unrelatedKey",
            "absentMarker",
        )
        .await;
        let got = bearer_failure(
            &api,
            &fixture,
            response,
            "cacheReadInputTokens",
            "absentMarker",
        )
        .await;
        assert!(
            clean
                .error_message
                .as_deref()
                .is_some_and(|s| s.contains("bad")),
            "{clean:?}"
        );
        assert_eq!(got.error_message, clean.error_message);
        assert_eq!(
            json!(got)["diagnostics"][0]["details"]["requestId"],
            "clean-id"
        );
    }

    async fn check_publication(
        api: &dyn ChatApi,
        fixture: &Value,
        response: ResponseTemplate,
        expected: Value,
    ) {
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, fixture);
        Mock::given(method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        let mut options = StreamOptions::default();
        options.api_key = Some("unrelatedKey".into());
        let mut stream = api.stream(&model, normalize_context(&context), options);
        let check = |message: &AssistantMessage, terminal: bool| {
            let actual = json!(message);
            for (path, want) in expected.as_object().into_iter().flatten() {
                let got = actual.pointer(path);
                if terminal || got.is_some() {
                    assert_eq!(got, Some(want), "{path}: {actual}");
                }
            }
        };
        check(stream.partial(), false);
        let mut errors = 0;
        while let Some(event) = stream.next().await {
            let terminal = matches!(event, AssistantMessageEvent::Error { .. });
            check(stream.partial(), terminal);
            if let AssistantMessageEvent::Error { error_message, .. } = event {
                errors += 1;
                assert_eq!(error_message, expected["/errorMessage"], "terminal event");
            }
        }
        assert_eq!(errors, 1, "one terminal failure");
        check(&stream.result().await, true);
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "one request");
        assert_eq!(
            requests[0].headers["authorization"], "Bearer unrelatedKey",
            "unrelated credential control"
        );
    }

    #[cfg(feature = "bedrock")]
    fn bedrock_depth_expectation(code: &str, id: &str) -> Value {
        // Bedrock omits diagnostic fields over 200 units before enqueue.
        let mut details = json!({"status":400});
        if code.len() <= 200 {
            details["errorCode"] = code.into();
        }
        if id.len() <= 200 {
            details["requestId"] = id.into();
        }
        let message = if code.len() > 200 {
            "<redacted>".into()
        } else {
            format!("{code}: denied")
        };
        json!({"/errorMessage":message,"/diagnostics/0/details":details})
    }

    #[tokio::test]
    async fn isolated_field_depths() {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let pi = PiMessagesApi::new(Arc::clone(&http), Arc::new(MapEnv::new([])));
        let fixture = vector("vectors/ai/pi-messages-stream.json");
        let rows = [
            "responseId",
            "responseModel",
            "providerThinkingLevel",
            "diagnosticKey",
            "diagnosticValue",
            "rawStopReason",
            "errorMessage",
            #[cfg(feature = "bedrock")]
            "requestId",
            #[cfg(feature = "bedrock")]
            "errorCode",
        ];
        for field in rows {
            for n in [128, 256] {
                let value = deep(n);
                let want = if n == 128 { &value } else { "<redacted>" };
                match field {
                    "diagnosticKey" | "diagnosticValue" => {
                        let entry = |s: &str| {
                            if field == "diagnosticKey" {
                                json!({(s):"clean"})
                            } else {
                                json!({"clean":s})
                            }
                        };
                        let body = json!({"error":{"message":"denied","nested":[entry(&value)]}});
                        let expected = json!({"/errorMessage":"400 Bad Request: denied","/diagnostics/0/details/error/nested":[entry(want)]});
                        check_publication(
                            &pi,
                            &fixture,
                            ResponseTemplate::new(400).set_body_json(body),
                            expected,
                        )
                        .await;
                    }
                    "rawStopReason" => {
                        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(
                            Arc::clone(&http),
                        );
                        let event = json!({"type":"response.completed","response":{"id":"clean-id","status":value}});
                        let message = if n == 128 {
                            format!("Unhandled stop reason: {want}")
                        } else {
                            "<redacted>".into()
                        };
                        let expected = json!({"/rawStopReason":want,"/responseId":"clean-id","/errorMessage":message});
                        check_publication(
                            &api,
                            &vector("vectors/ai/openai-responses-stream.json")["cases"][0],
                            sse(format!("data: {event}\n\n")),
                            expected,
                        )
                        .await;
                    }
                    #[cfg(feature = "bedrock")]
                    "requestId" | "errorCode" => {
                        let api =
                            ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi::new(
                                Arc::clone(&http),
                                Arc::new(MapEnv::new([])),
                            );
                        let code = if field == "errorCode" {
                            format!("{value}Exception")
                        } else {
                            "CleanException".into()
                        };
                        let id = if field == "requestId" {
                            value.as_str()
                        } else {
                            "clean-id"
                        };
                        let expected = bedrock_depth_expectation(&code, id);
                        let response = ResponseTemplate::new(400)
                            .insert_header("x-amzn-requestid", id)
                            .set_body_json(json!({"code":code,"message":"denied"}));
                        check_publication(
                            &api,
                            &vector("vectors/ai/bedrock-stream.json"),
                            response,
                            expected,
                        )
                        .await;
                    }
                    _ => {
                        let mut event = json!({
                            "type":"error", "reason":"error", "usage":ovo_ai::types::usage::Usage::default(),
                            "responseId":"clean-id", "responseModel":"clean-model",
                            "providerThinkingLevel":"low", "errorMessage":"denied"
                        });
                        let mut expected = json!({
                            "/responseId":"clean-id", "/responseModel":"clean-model",
                            "/providerThinkingLevel":"low", "/errorMessage":"denied"
                        });
                        event[field] = value.clone().into();
                        expected[format!("/{field}")] = want.into();
                        check_publication(
                            &pi,
                            &fixture,
                            sse(format!("data: {{\"type\":\"start\"}}\n\ndata: {event}\n\n")),
                            expected,
                        )
                        .await;
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn pi_checks_the_finished_status_string() {
        let api = PiMessagesApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let result = bearer_failure(
            &api,
            &vector("vectors/ai/pi-messages-stream.json"),
            ResponseTemplate::new(401).set_body_string("denied"),
            "Unauthorized",
            "absentMarker",
        )
        .await;
        assert_eq!(
            result.error_message.as_deref(),
            Some("<redacted>"),
            "canonical status"
        );
    }

    #[tokio::test]
    async fn unfinished_calls_keep_identity_but_withhold_error() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for kind in ["function_call", "custom_tool_call"] {
            let added = json!({"type":"response.output_item.added","output_index":0,"item":{"type":kind,"name":"tool","id":"item_id","call_id":"wireMarker"}});
            let done = json!({"type":"response.completed","response":{"status":"completed"}});
            for (key, want) in [
                ("wireMarker", "<redacted>"),
                (
                    "unrelatedKey",
                    "OpenAI Responses stream completed with an unfinished tool call: tool (wireMarker|item_id)",
                ),
            ] {
                let response = ResponseTemplate::new(200).set_body_raw(
                    format!("data: {added}\n\ndata: {done}\n\n"),
                    "text/event-stream",
                );
                let result = bearer_failure(&api, fixture, response, key, "absentMarker").await;
                assert_eq!(result.error_message.as_deref(), Some(want), "{kind} error");
                assert_eq!(
                    json!(result)["content"][0]["id"],
                    "wireMarker|item_id",
                    "{kind} content"
                );
            }
        }
    }

    #[tokio::test]
    async fn incomplete_preserves_original_hint() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        for (code, hint) in LIMITS {
            let event = json!({"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":code}}});
            for (key, message) in [
                ("unrelatedKey", format!("Response incomplete: {code}{hint}")),
                (code, "<redacted>".to_owned()),
            ] {
                let response = ResponseTemplate::new(200)
                    .set_body_raw(format!("data: {event}\n\n"), "text/event-stream");
                let result = bearer_failure(&api, fixture, response, key, key).await;
                assert_eq!(result.error_message, Some(message), "incomplete guidance");
            }
        }
    }

    #[tokio::test]
    async fn responses_ignores_short_placeholders() {
        let api = ovo_ai::api::openai_responses::OpenAiResponsesApi::new(Arc::new(
            HttpClient::new(HttpClientConfig::default()),
        ));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let (code, hint) = LIMITS[0];
        for (key, text, suffix) in [
            ("OpenAI", "denied", ""),
            ("usage", code, hint),
            ("ChatGPT", code, hint),
            ("test", "contest", ""),
        ] {
            let response = ResponseTemplate::new(400).set_body_string(text);
            let result = bearer_failure(&api, fixture, response, key, "absentMarker").await;
            assert_eq!(
                result.error_message,
                Some(format!("OpenAI API error (400): 400 {text}{suffix}")),
                "trusted label or hint for {key}"
            );
        }
    }

    #[tokio::test]
    async fn clean_sibling_cannot_mask_a_missed_cut() {
        let key = "exampleProbePrefix+aTail";
        let headers = [("Api-Key", key), ("X-Api-Key", "otherMarker")];
        let raw = format!(
            r#"{{"message":"{}{key}","other":"clean"}}"#,
            "a".repeat(4000 - 12 - "exampleProbePrefix".len())
        );
        assert_eq!(
            transport_denial(&headers, &headers, &raw, "exampleProbePrefix").await,
            "400: <redacted>",
            "only the crossing key matches"
        );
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
                    assert_eq!(
                        text,
                        format!("OpenAI API error (400): <redacted>{expected}")
                    );
                }
            }
        }
    }

    pub(super) async fn matrix(marker: &str, head: &str, tail: &str) {
        cuts(head, tail).await;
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
    fn provider_credential_echoes_are_redacted(marker in "echo[A-Z0-9]{10}", head in "[A-Z]{18}", tail in r"[!#-\[\]-~]{8,16}") {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("test runtime: {error}"))
            .block_on(echoes::matrix(&marker, &head, &tail));
    }
}
