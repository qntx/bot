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
        while let Some(event) = stream.next().await {
            let partial = stream.partial();
            assert!(
                !format!("{event:?} {partial:?} {} {}", json!(event), json!(partial))
                    .contains(marker),
                "live credential echo"
            );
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
        assert!(
            !format!("{result:?} {}", json!(result)).contains(marker),
            "final credential echo"
        );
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
        let events = format!("data: {{\"type\":\"start\"}}\n\ndata: {terminal}\n\n");
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
            .mount(&server)
            .await;
        let mut abort_options = StreamOptions::default();
        abort_options.api_key = Some(token.clone().into());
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
        let message = json!(abort_result);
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

    fn echoes(request: &wiremock::Request, marker: &str) -> Vec<String> {
        let mut forms = Vec::new();
        for name in HEADERS {
            let Some(value) = request.headers.get(name) else {
                continue;
            };
            let value = value
                .to_str()
                .unwrap_or_else(|error| panic!("invalid {name}: {error}"))
                .trim();
            assert!(value.contains(marker), "unexpected credential in {name}");
            forms.push(value.to_owned());
            if let Some((scheme, token)) = value.split_once(' ')
                && scheme.eq_ignore_ascii_case("bearer")
            {
                forms.push(token.to_owned());
                forms.push(url::form_urlencoded::byte_serialize(token.as_bytes()).collect());
            }
        }
        assert!(
            forms.len() >= HEADERS.len(),
            "expected simultaneous credentials"
        );
        forms
    }

    async fn invoke(
        server: &MockServer,
        provider: &dyn Provider,
        model: &Model,
        marker: &str,
        response: ResponseTemplate,
    ) -> (Value, Vec<String>) {
        server.reset().await;
        Mock::given(method("POST"))
            .respond_with(response)
            .mount(server)
            .await;
        let context = serde_json::from_value(
            json!({"messages":[{"role":"user","content":"hi","timestamp":0}]}),
        )
        .unwrap_or_else(|error| panic!("context: {error}"));
        let stream = provider.stream(model, normalize_context(&context), options(marker));
        let mut result = observe(stream, marker, StopReason::Error).await;
        let requests = captured(server).await;
        assert_eq!(
            requests.len(),
            1,
            "{}/{}: {:?}",
            provider.id(),
            model.api,
            result.error_message
        );
        result.timestamp = 0;
        result.duration_ms = None;
        (json!(result), echoes(&requests[0], marker))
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

    async fn route_limits(
        server: &MockServer,
        provider: &dyn Provider,
        model: &Model,
        marker: &str,
        credential: &str,
    ) {
        let api = model.api.as_str();
        let overflow = ResponseTemplate::new(400).set_body_raw(
            format!("{}{marker}", "a".repeat(65537 - marker.len())),
            "application/json",
        );
        let (withheld, _) = invoke(server, provider, model, marker, overflow).await;
        assert!(
            withheld["errorMessage"]
                .as_str()
                .is_some_and(|text| text.contains("response body exceeded 65536 bytes")),
            "wrong overflow message on {api}"
        );
        let cut = |text: &str| {
            ResponseTemplate::new(400).set_body_json(
                json!({"error":{"message":format!("😀{}{text}tail","a".repeat(3979))}}),
            )
        };
        if matches!(
            api,
            "openai-completions"
                | "openai-responses"
                | "azure-openai-responses"
                | "mistral-conversations"
        ) {
            let (got, _) = invoke(server, provider, model, marker, cut(credential)).await;
            let (want, _) = invoke(
                server,
                provider,
                model,
                "different-marker",
                cut("<redacted>"),
            )
            .await;
            assert_eq!(got, want, "body cut for {}/{api}", provider.id());
            assert!(
                got["errorMessage"]
                    .as_str()
                    .is_some_and(|text| text.contains("... [truncated ")),
                "missing cut for {api}"
            );
        }
    }

    async fn route(server: &MockServer, provider: &dyn Provider, model: &Model, marker: &str) {
        let api = model.api.as_str();
        let clean = ResponseTemplate::new(400)
            .set_body_json(json!({"error":{"message":"permission denied"}}));
        let (control, forms) = invoke(server, provider, model, marker, clean.clone()).await;
        let (other, _) = invoke(server, provider, model, "different-marker", clean).await;
        assert_eq!(control, other, "clean control for {api}");
        route_limits(server, provider, model, marker, &forms[0]).await;
        let joined = forms.join("|");
        let replaced = vec!["<redacted>"; forms.len()].join("|");
        let http = |text: &str| {
            ResponseTemplate::new(400)
                .set_body_json(json!({"error":{"message":format!("echo {text} {text}")}}))
        };
        let stream =
            ResponseTemplate::new(200).set_body_raw(stop(api, &joined), "text/event-stream");
        let (stopped, _) = invoke(server, provider, model, marker, stream).await;
        assert_eq!(stopped["rawStopReason"], replaced, "unknown stop for {api}");
        assert!(
            stopped["errorMessage"]
                .as_str()
                .is_some_and(|text| text.contains(&replaced)),
            "stop error for {api}"
        );
        if matches!(api, "openai-completions" | "mistral-conversations") {
            assert_eq!(
                stopped["content"][0]["text"], "sk-synthetic-content",
                "generated text must survive"
            );
        }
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
        for (actual, expected) in [
            (http(&joined), http(&replaced)),
            (error(&joined), error(&replaced)),
        ] {
            let (got, _) = invoke(server, provider, model, marker, actual).await;
            let (want, _) = invoke(server, provider, model, "different-marker", expected).await;
            assert_eq!(got, want, "{}/{api}", provider.id());
            assert!(
                got.to_string().contains("<redacted>")
                    || got["errorMessage"] == "Invalid Mistral streaming event",
                "missing error echo on {api}"
            );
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
        while let Some(event) = stream.next().await {
            assert!(
                !format!("{event:?} {:?}", stream.partial()).contains(phrase),
                "live strict diagnostic leaked"
            );
        }
        let result = stream.result().await;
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
        assert!(
            !json!(result).to_string().contains(phrase),
            "final strict diagnostic leaked"
        );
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

    #[cfg(feature = "bedrock")]
    /// parity: AI-API-BEDROCK
    async fn bedrock(marker: &str) {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
        use ovo_ai::api::bedrock_converse_stream::BedrockConverseStreamApi;

        use crate::bedrock_stream::{event_frame, message_start_frame};

        let server = MockServer::start().await;
        let fixture = vector("vectors/ai/bedrock-stream.json");
        let (model, context) = local_fixture(&server, &fixture);
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(HttpClientConfig::default())),
            Arc::new(MapEnv::new([])),
        );
        let token = format!("{marker}default");
        let mut echo = token.clone();
        for i in 1..5 {
            let form = format!("{marker}{i}%+ \"\\end");
            echo.push('|');
            echo.push_str(&form);
            echo.push('|');
            echo.extend(url::form_urlencoded::byte_serialize(form.as_bytes()));
        }
        let exception = Message::new(json!({"message":echo}).to_string().into_bytes())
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
            &json!({"stopReason":echo}).to_string(),
        ));
        stop.extend(event_frame(
            "contentBlockDelta",
            r#"{"contentBlockIndex":0,"delta":{"text":"visible"}}"#,
        ));
        for response in [
            ResponseTemplate::new(403).set_body_json(json!({"message":echo})),
            ResponseTemplate::new(200).set_body_bytes(bytes),
            ResponseTemplate::new(200).set_body_bytes(stop),
        ] {
            server.reset().await;
            Mock::given(method("POST"))
                .respond_with(response.insert_header("x-amzn-requestid", token.as_str()))
                .mount(&server)
                .await;
            let result = observe(
                api.stream(&model, normalize_context(&context), options(marker)),
                marker,
                StopReason::Error,
            )
            .await;
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 1, "Bedrock request count");
            assert_eq!(
                requests[0].headers["authorization"],
                format!("Bearer {token}"),
                "transport bearer"
            );
            for (i, name) in HEADERS.iter().enumerate().skip(1) {
                assert_eq!(
                    requests[0].headers[*name],
                    format!("bEaReR {marker}{i}%+ \"\\end"),
                    "Bedrock {name}"
                );
            }
            assert!(
                result
                    .error_message
                    .as_ref()
                    .is_some_and(|message| message.contains(&["<redacted>"; 9].join("|"))),
                "Bedrock error message"
            );
            assert_eq!(
                json!(result)["diagnostics"][0]["details"]["requestId"],
                "<redacted>",
                "Bedrock request ID"
            );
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
                    &[("X-Api-Key", marker)],
                    &RequestPolicy::default(),
                    &tokio_util::sync::CancellationToken::new(),
                    &|| 0.5,
                )
                .await
                .err()
                .unwrap_or_else(|| panic!("expected provider error"));
            assert!(
                !format!("{err:?}").contains(marker),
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
                json!(result)["diagnostics"][0]["details"]["body"],
                pi,
                "pi diagnostic text"
            );
            let requests = captured(&server).await;
            assert_eq!(requests.len(), 2, "one HTTP request and one pi request");
            assert_eq!(requests[0].headers["x-api-key"], marker, "HTTP key on wire");
            assert_eq!(
                requests[1].headers["authorization"],
                format!("Bearer {marker}"),
                "pi key on wire"
            );
        }
    }

    /// parity: AI-API-OPENAI-RESPONSES
    async fn response_hint() {
        use ovo_ai::api::openai_responses::OpenAiResponsesApi;
        let marker = "subscription_sharing_usage_limit_exceeded";
        let fixture = &vector("vectors/ai/openai-responses-stream.json")["cases"][0];
        let api = OpenAiResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let server = MockServer::start().await;
        let (model, context) = local_fixture(&server, fixture);
        let mut options = StreamOptions::default();
        options.api_key = Some(marker.to_owned().into());
        let error = json!({"error":{"message":"limit","code":marker}});
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(error))
            .mount(&server)
            .await;
        let result = observe(
            api.stream(&model, normalize_context(&context), options),
            marker,
            StopReason::Error,
        )
        .await;
        let requests = captured(&server).await;
        assert_eq!(requests.len(), 1, "usage rejection request count");
        assert_eq!(
            requests[0].headers["authorization"],
            format!("Bearer {marker}"),
            "usage credential on wire"
        );
        let message = result
            .error_message
            .unwrap_or_else(|| panic!("missing usage message"));
        assert!(
            message.contains("<redacted>") && message.contains("Check your ChatGPT usage"),
            "usage hint lost"
        );
    }

    pub(super) async fn matrix(marker: &str) {
        pi_echo(marker).await;
        limits(marker).await;
        routes(marker).await;
        strict_fallback().await;
        #[cfg(feature = "bedrock")]
        bedrock(marker).await;
        response_hint().await;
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
    fn provider_credential_echoes_are_redacted(marker in "echo[A-Z0-9]{10}") {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap_or_else(|error| panic!("test runtime: {error}"))
            .block_on(echoes::matrix(&marker));
    }
}
