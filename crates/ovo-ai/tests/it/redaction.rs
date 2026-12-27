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
            Some("400 Bad Request: <redacted>"),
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
            let expected = if api == "bedrock-converse-stream" && i == 0 {
                format!("Bearer {marker}default")
            } else {
                format!("bEaReR {marker}{i}%+ \"\\end")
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

    async fn raw_stop(route: &Route<'_>, marker: &str) {
        let token = format!(r"{marker}\u0061tail");
        let body = stop(route.api, "placeholder").replace("placeholder", &token);
        route.server.reset().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .mount(route.server)
            .await;
        let mut opts = StreamOptions::default();
        opts.api_key = Some(token.clone().into());
        opts.headers = json!({"Api-Key":token}).as_object().cloned();
        let result = observe((route.stream)(opts), marker, StopReason::Error).await;
        let requests = captured(route.server).await;
        assert_eq!(requests.len(), 1, "raw stop on {}", route.api);
        assert_eq!(requests[0].headers["api-key"], token, "wire marker");
        assert_eq!(
            result.raw_stop_reason.as_deref(),
            Some("<redacted>"),
            "raw stop"
        );
        assert_eq!(
            result.error_message.as_deref(),
            Some("<redacted>"),
            "stop failure"
        );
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
        raw_stop(&route, marker).await;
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
            let stream =
                ResponseTemplate::new(200).set_body_raw(stop(api, &form), "text/event-stream");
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
                _ => "400".to_owned(),
            };
            assert_eq!(
                got["errorMessage"],
                format!("{prefix}: <redacted>"),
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
        assert_eq!(
            diagnostics[0]
                .error
                .as_ref()
                .map(|info| info.message.as_str()),
            Some("400: <redacted>"),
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
            for (response, want) in [
                (http(&form), "400 Bad Request: <redacted>"),
                (failed(&form), "<redacted>"),
                (cut, "400 Bad Request: <redacted>"),
            ] {
                let (got, _) = route.invoke(marker, response).await;
                assert_eq!(got["errorMessage"], want, "pi independent echo");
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
            for (response, want) in bedrock_responses(&form).into_iter().zip([
                "403: <redacted>",
                "Validation error: <redacted>",
                "<redacted>",
            ]) {
                let (message, _) = route.invoke(marker, response).await;
                assert_eq!(message["errorMessage"], want, "Bedrock independent echo");
                assert!(
                    message["diagnostics"][0].get("details").is_none(),
                    "Bedrock kept details"
                );
                if want == "<redacted>" {
                    assert_eq!(message["rawStopReason"], want, "Bedrock stop");
                }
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
        let clean = r#"{  "clean" : [ "unchanged\n" ] }"#;
        for (raw, display) in [
            (format!("{}{marker}tail", prefix(3994)), "<redacted>"),
            (format!("{}{marker}tail", prefix(8186)), "<redacted>"),
            (clean.to_owned(), clean),
            (
                format!(r#"{{  "{escaped}" : [ "{escaped}" ] }}"#),
                "<redacted>",
            ),
            (
                format!(r#"{{ "message": "{wire_token}", "other": "{escaped}" }}"#),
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
            assert_eq!(
                result.error_message,
                Some(format!("400 Bad Request: {display}")),
                "pi limit"
            );
            let details = &json!(result)["diagnostics"][0]["details"];
            if display == "<redacted>" {
                assert!(details.is_null(), "pi retained body after a match");
            } else {
                assert_eq!(details["body"], display, "pi clean body");
            }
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
            let withheld = bearer == token;
            assert_eq!(
                result.error_message,
                Some(if withheld {
                    "403: <redacted>".into()
                } else {
                    format!("{expected}: denied")
                }),
                "Bedrock code before splitting"
            );
            let diagnostic = &json!(result)["diagnostics"][0];
            assert_eq!(
                diagnostic["type"], "bedrock_response_failure",
                "Bedrock denial"
            );
            assert_eq!(
                diagnostic["details"],
                if withheld {
                    Value::Null
                } else {
                    json!({"status":403,"errorCode":expected})
                },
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
        assert_eq!(http.body.as_deref(), Some(raw), "SDK body");
        http.message
    }

    #[tokio::test]
    async fn pi_withholds_form_encoded_wire_bytes() {
        let bytes = b"wireMarker\xe9tail";
        let form: String = url::form_urlencoded::byte_serialize(bytes).collect();
        for echo in [form.clone(), format!("Bearer+{form}")] {
            pi_bytes("wireMarkerétail", bytes, &echo, "wireMarker").await;
            pi_bytes(
                "wireMarkerétail\u{a0}",
                b"wireMarker\xe9tail\xa0",
                &echo,
                "wireMarker",
            )
            .await;
        }
    }

    async fn raw_json_cut(second: &str) {
        let key = r"exampleProbePrefix\u0061sharedTail";
        let headers = [("Api-Key", key), ("X-Api-Key", second)];
        let start = r#"{"message":""#;
        let pad = "a".repeat(4000 - start.len() - "exampleProbePrefix".len());
        let raw = format!(r#"{start}{pad}{key}","other":"{second}"}}"#);
        assert_eq!(
            transport_denial(&headers, &headers, &raw, "exampleProbePrefix").await,
            "400: <redacted>",
            "intact JSON before decoding {second}"
        );
    }

    #[tokio::test]
    async fn raw_match_precedes_nested_edit() {
        raw_json_cut("sharedTail").await;
    }

    #[tokio::test]
    async fn raw_match_precedes_sibling_edit() {
        raw_json_cut("unrelatedKey").await;
    }

    #[tokio::test]
    async fn mixed_echoes_are_withheld() {
        let key = r"exampleProbePrefix\nsharedTail";
        let headers = [("Api-Key", key)];
        let raw = format!("before {key} and exampleProbePrefix%5CnsharedTail after");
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

    async fn pi_bytes(key: &str, bytes: &[u8], echo: impl AsRef<[u8]>, marker: &str) {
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
            .respond_with(ResponseTemplate::new(400).set_body_bytes(echo.as_ref()))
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
        assert!(
            json!(result)["diagnostics"][0].get("details").is_none(),
            "pi byte denial kept details"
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
        let deep = format!("{}u0041", "\\".repeat(256));
        for (end, suffix) in [(phrase.len(), ""), (4000, ""), (4001, ""), (4000, &deep)] {
            let pad = "a".repeat(end - phrase.len());
            let raw = format!("{pad}{phrase} unavailable{suffix}");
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
                if key == phrase || !suffix.is_empty() {
                    assert!(
                        text == format!("403: <redacted>{}", if end <= 4000 { hint } else { "" }),
                        "masked Bedrock body"
                    );
                }
            }
        }
    }

    async fn wire_spellings(head: &str, tail: &str) {
        let key = format!("{head}é+%\"\\n{tail}\u{a0}");
        let wire = key
            .chars()
            .map(|ch| u8::try_from(ch).unwrap_or_else(|_| panic!("non-ByteString input")))
            .collect::<Vec<_>>();
        let mut forms = std::collections::BTreeSet::new();
        let mut http_forms = std::collections::BTreeSet::new();
        for prefix in ["", "Bearer "] {
            let bytes = [prefix.as_bytes(), &wire].concat();
            pi_bytes(&key, &wire, &bytes, &head[..5]).await;
            for (raw, text) in [
                (&bytes[..], key.as_str()),
                (&bytes[..bytes.len() - 1], key.trim()),
            ] {
                forms.insert(url::form_urlencoded::byte_serialize(raw).collect::<String>());
                let lossy = String::from_utf8_lossy(raw).into_owned();
                for (set, value) in [
                    (&mut forms, lossy),
                    (&mut http_forms, format!("{prefix}{text}")),
                ] {
                    let quoted = json!(value).to_string();
                    set.insert(quoted[1..quoted.len() - 1].to_owned());
                    set.insert(url::form_urlencoded::byte_serialize(value.as_bytes()).collect());
                    set.insert(value);
                }
            }
        }
        let bearer = format!("Bearer {key}");
        let headers = [("Authorization", bearer.as_str())];
        for echo in forms.union(&http_forms) {
            let clean = [("Authorization", "Bearer unrelatedKey")];
            let control = format!("before {echo} after");
            assert_eq!(
                transport_denial(&clean, &clean, &control, "unrelatedKey").await,
                format!("400: {control}"),
                "clean spelling"
            );
            for offset in 0..=echo.encode_utf16().count() + 2 {
                let body =
                    |limit: usize| format!("{}{echo} denied", "a".repeat(limit + 1 - offset));
                pi_bytes(&key, &wire, body(8192), &head[..5]).await;
                if http_forms.contains(echo) {
                    assert_eq!(
                        transport_denial(&headers, &headers, &body(4000), &head[..5]).await,
                        "400: <redacted>",
                        "HTTP spelling at offset {offset}"
                    );
                }
            }
        }
    }

    async fn overlaps(head: &str, tail: &str) {
        wire_spellings(head, tail).await;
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
                assert!(
                    pi.is_null(),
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
        assert!(details.is_null(), "overlapping key and values");
    }

    #[tokio::test]
    async fn decoded_overlaps_precede_compaction() {
        let token = r"exampleProbePrefix\nsharedTail";
        let headers = [("Api-Key", token), ("X-Api-Key", "sharedTail")];
        let raw = format!(r#"{{ "message": "before {token} after", "safe": 1 }}"#);
        let result = transport_denial(&headers, &headers, &raw, "exampleProbePrefix").await;
        assert_eq!(result, "400: <redacted>", "whole decoded field");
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
        assert_eq!(
            result.error_message.as_deref(),
            Some("400 Bad Request: <redacted>"),
            "whole pi overlap"
        );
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
            if bearer == token {
                assert!(details.is_null(), "pi cut kept details");
                continue;
            }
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
                    String::from("400 Bad Request: <redacted>")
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
                if bearer == other {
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
                } else {
                    assert!(
                        diagnostic.get("details").is_none()
                            && diagnostic["error"].get("code").is_none(),
                        "pi kept a sibling after {escape}"
                    );
                }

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
                    Some(if bearer == other {
                        "safe"
                    } else {
                        "<redacted>"
                    }),
                    "pi terminal model"
                );
                assert_eq!(
                    result.error_message.as_deref(),
                    Some(if bearer == other {
                        "denied"
                    } else {
                        "<redacted>"
                    }),
                    "pi terminal message"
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
        // JSON encoding restores the literal backslash just beyond the cut.
        let padding = "a".repeat(4000 - r#"{"message":""#.len() - marker.len());
        let error = json!({"message":format!("{padding}{marker}\nTail")});
        let text = response_error(error, &format!(r"{marker}\nTail")).await;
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
                    Some("403: <redacted>"),
                    "masked code"
                );
                assert_eq!(
                    json!(message)["diagnostics"][0]["details"],
                    Value::Null,
                    "exception classification"
                );
            }
        }
    }

    #[tokio::test]
    async fn anthropic_withholds_matching_transformation_details() {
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
    async fn responses_withhold_entire_stream_failure_but_keep_the_hint() {
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let (code, hint) = LIMITS[0];
        for event in [
            json!({"error":{"message":code,"other":"safe"}}),
            json!({"type":"response.failed","response":{"error":{"message":code,"code":"safe"}}}),
        ] {
            let sse = ResponseTemplate::new(200)
                .set_body_raw(format!("data: {event}\n\n"), "text/event-stream");
            let result = bearer_failure(&api, fixture, sse, code, code).await;
            assert_eq!(
                result.error_message,
                Some(format!("<redacted>{hint}")),
                "SSE failure keeps only fixed guidance"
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

    pub(super) async fn matrix(marker: &str, head: &str, tail: &str) {
        overlaps(head, tail).await;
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
    fn provider_credential_echoes_are_redacted(marker in "echo[A-Z0-9]{10}", head in "[A-Z]{18}", tail in "[a-z]{10}") {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("test runtime: {error}"))
            .block_on(echoes::matrix(&marker, &head, &tail));
    }
}
