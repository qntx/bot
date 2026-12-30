//! Replays the anthropic-messages response vectors: each scripted SSE body
//! (or error response) is served by a local server and streamed through
//! `AnthropicMessagesApi`; events, response callbacks, request counts and the
//! final message must equal what the published adapter produced.

use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::api::anthropic_messages::AnthropicMessagesApi;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::StreamOptions;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::Message;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::Value;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// An event as the generator records it: terminal events keep type and reason.
fn recorded(
    event: &AssistantMessageEvent,
    partial: &ovo_ai::types::message::AssistantMessage,
) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            serde_json::json!({ "type": value["type"], "reason": value["reason"] })
        }
        AssistantMessageEvent::ToolcallStart { .. } => {
            let mut partial: Value =
                ovo_ai::json::to_string(&Message::Assistant(Box::new(partial.clone())))
                    .and_then(|text| ovo_ai::json::from_str(&text))
                    .unwrap_or_else(|e| panic!("partial: {e}"));
            if let Some(object) = partial.as_object_mut() {
                object.shift_remove("timestamp");
            }
            if let Some(object) = value.as_object_mut() {
                object.insert(String::from("partial"), partial);
            }
            value
        }
        _ => value,
    }
}

enum StrictTools {
    Off,
    Downgrade,
    Capped,
}

async fn anthropic_error(
    response: ResponseTemplate,
    marker: &str,
    strict: StrictTools,
) -> ovo_ai::types::message::AssistantMessage {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(response)
        .up_to_n_times(1)
        .mount(&server)
        .await;
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let mut context = vectors["context"].clone();
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    if !matches!(strict, StrictTools::Off) {
        model.compat = Some(serde_json::Map::from_iter([(
            "supportsStrictTools".into(),
            Value::Bool(true),
        )]));
        context["tools"] = serde_json::json!([{
            "name":"read", "description":"read", "parameters":{"type":"object","properties":{}},
            "constrainedSampling":{"type":"json_schema","strict":"prefer"}
        }]);
        let sse = vectors["cases"][0]["sse"]
            .as_str()
            .unwrap_or_else(|| panic!("missing success script"));
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;
    }
    let context: Context =
        serde_json::from_value(context).unwrap_or_else(|e| panic!("context: {e}"));
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
    options.base.api_key = Some("synthetic-base".into());
    options.base.headers = Some(serde_json::Map::from_iter([(
        "X-Api-Key".into(),
        Value::from(format!("{marker}+suffix")),
    )]));
    options.base.max_retries = Some(1);
    let callbacks = super::provider_retry::capture_callbacks(&mut options.base);
    let stream = api.stream_with(&model, normalize_context(&context), options);
    let result = super::provider_retry::private_result(stream, &[marker], &callbacks).await;
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("request recording disabled"));
    assert_eq!(
        requests.len(),
        if matches!(strict, StrictTools::Downgrade) {
            2
        } else {
            1
        },
        "Anthropic request count"
    );
    for request in &requests {
        assert!(
            request.headers["x-api-key"] == format!("{marker}+suffix"),
            "unexpected effective x-api-key"
        );
    }
    if !matches!(strict, StrictTools::Off) {
        let first: Value = requests[0]
            .body_json()
            .unwrap_or_else(|e| panic!("request JSON: {e}"));
        assert_eq!(
            first["tools"][0]["strict"], true,
            "first attempt must be strict"
        );
    }
    if matches!(strict, StrictTools::Downgrade) {
        let retry: Value = requests[1]
            .body_json()
            .unwrap_or_else(|e| panic!("request JSON: {e}"));
        assert!(
            retry["tools"][0].get("strict").is_none(),
            "retry must drop strict mode"
        );
    }
    result
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key() {
    let mut config = HttpClientConfig::default();
    config.idle_timeout = None;
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(config)));
    super::provider_retry::body_schedules(&api, &vector("vectors/ai/anthropic-stream.json")).await;
    let marker = format!("synthetic-override-{}", std::process::id());
    let response = ResponseTemplate::new(429)
        .insert_header("retry-after", "61")
        .insert_header("x-echo", format!("{marker}+suffix"))
        .set_body_json(serde_json::json!({ "message": format!("busy {marker}+suffix") }));
    let result = anthropic_error(response, &marker, StrictTools::Off).await;
    assert_eq!(
        result.error_message.as_deref(),
        Some("Server requested 61s retry delay (max: 60s). 429 busy <redacted>")
    );
    // The observer's joined "true, false" must not replace the last wire
    // value used by the existing retry classifier.
    let veto = ResponseTemplate::new(429)
        .append_header("x-should-retry", "true")
        .append_header("x-should-retry", "false")
        .insert_header("retry-after", "61")
        .set_body_string("busy");
    let vetoed = anthropic_error(veto, &marker, StrictTools::Off).await;
    assert_eq!(vetoed.error_message.as_deref(), Some("429 busy"));
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_header_names() {
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let marker = format!("name{}", std::process::id());
    for letter in 'A'..='Z' {
        let key = format!("{marker}{letter}");
        let control = key.to_ascii_lowercase();
        let reply = format!(
            "HTTP/1.1 429 Busy\r\nRetry-After: 61\r\nX-{key}: foo\r\nX-Control: {control}\r\nContent-Length: 0\r\n\r\n"
        );
        let (calls, _) = super::provider_retry::header_callbacks(
            &api,
            &vectors,
            "x-api-key",
            &key,
            reply.as_bytes(),
            &[&key],
        )
        .await;
        assert_eq!(calls.len(), 1);
        let headers = calls[0]["headers"].as_object().unwrap();
        assert!(
            headers.keys().all(|name| !name.contains(&marker)),
            "normalized name leaked the key"
        );
        assert!(
            headers["x-control"] == control,
            "ordinary values are case-sensitive"
        );
    }
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_fetch_bytes() {
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let marker = format!("bytes{}", std::process::id());
    let key = format!("{marker}é");
    let mut reply = b"HTTP/1.1 429 Busy\r\nRetry-After: 61\r\nX-Detail: caf\xe9\r\n".to_vec();
    reply.extend_from_slice(format!("X-Wire: {key}\r\nX-Latin: {marker}").as_bytes());
    reply.extend_from_slice(b"\xe9\r\nContent-Length: 0\r\n\r\n");
    let (calls, _) =
        super::provider_retry::header_callbacks(&api, &vectors, "x-api-key", &key, &reply, &[&key])
            .await;
    let headers = &calls[0]["headers"];
    assert_eq!(headers["x-detail"], "café");
    assert!(
        !headers.to_string().contains(&marker),
        "credential survived byte projection"
    );
    assert!(headers["x-wire"] == "<redacted>" && headers["x-latin"] == "<redacted>");
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_after_disconnect() {
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let result = super::provider_retry::interrupted_error(&api, &vectors, 1).await;
    assert_eq!(
        result.error_message.as_deref(),
        Some("Server requested 61s retry delay (max: 60s). 429 <redacted>")
    );
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_complete_boundary() {
    let key = format!("synthetic-boundary-{}", std::process::id());
    let body = "s".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES);
    let response = ResponseTemplate::new(400).set_body_raw(body.clone(), "text/plain");
    let result = anthropic_error(response, &key, StrictTools::Off).await;
    assert_eq!(result.error_message.unwrap(), format!("400 {body}"));
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_cut() {
    let marker = format!("synthetic-cut-{}", std::process::id());
    for body in super::provider_retry::cut_echoes(&marker) {
        let response = ResponseTemplate::new(400).set_body_string(body);
        let result = anthropic_error(response, &marker, StrictTools::Off).await;
        assert_eq!(
            result.error_message.as_deref(),
            Some("400 response body exceeded 65536 bytes")
        );
    }
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_strict_fallback() {
    let marker = format!("synthetic-strict-{}", std::process::id());
    let response = ResponseTemplate::new(400).set_body_json(serde_json::json!({
        "error": {"type":"invalid_request_error","message":format!("The compiled grammar is too large {marker}+suffix")}
    }));
    let capped = response
        .clone()
        .insert_header("x-should-retry", "true")
        .insert_header("retry-after", "61");
    let result = anthropic_error(response, &marker, StrictTools::Downgrade).await;
    assert_eq!(result.stop_reason, ovo_ai::types::content::StopReason::Stop);
    let diagnostics = result.diagnostics.unwrap();
    assert_eq!(diagnostics[0].kind, "anthropic_strict_tools_fallback");
    assert!(
        diagnostics[0]
            .error
            .as_ref()
            .unwrap()
            .message
            .contains("The compiled grammar is too large")
    );
    let failure = anthropic_error(capped, &marker, StrictTools::Capped).await;
    assert_eq!(
        failure.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert!(failure.diagnostics.is_none());
    assert!(
        failure
            .error_message
            .unwrap()
            .starts_with("Server requested 61s retry delay (max: 60s). 400 ")
    );
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_stream() {
    let marker = format!("synthetic-stream-{}", std::process::id());
    let sse = format!(
        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{marker}+suffix\"}}}}\n\n"
    );
    let response = ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
    let result = anthropic_error(response, &marker, StrictTools::Off).await;
    assert_eq!(
        result.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert_eq!(result.raw_stop_reason.as_deref(), Some("<redacted>"));
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unhandled stop reason: <redacted>")
    );
}

async fn closed_event(record: &str, marker: &str) -> ovo_ai::types::message::AssistantMessage {
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{record}"
    );
    let (_, message) = super::provider_retry::header_callbacks(
        &api,
        &vector("vectors/ai/anthropic-stream.json"),
        "x-api-key",
        &format!("{marker}+suffix"),
        response.as_bytes(),
        &[marker],
    )
    .await;
    message
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_preserves_clean_eof() {
    let marker = format!("synthetic-eof-{}", std::process::id());
    for ending in ["", "\n", "\n\n"] {
        let record = format!("event: error\ndata: overloaded{ending}");
        let response = ResponseTemplate::new(200).set_body_raw(record, "text/event-stream");
        let result = anthropic_error(response, &marker, StrictTools::Off).await;
        assert_eq!(
            result.error_message.as_deref(),
            Some("overloaded"),
            "ending {ending:?}"
        );
        assert!(
            ovo_ai::retry::is_retryable_assistant_error(&result),
            "ending {ending:?}"
        );
    }
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_sse_eof() {
    let marker = format!("synthetic-close-x{}", std::process::id());
    for (suffix, cut) in super::provider_retry::suffix_cuts() {
        for (reason, ending, retryable) in [("busy", "", false), ("overloaded", "\n", true)] {
            let data = format!(
                "event: error\ndata: {reason} {marker}{}{ending}",
                &suffix[..cut]
            );
            let result = closed_event(&data, &marker).await;
            assert_eq!(result.error_message.as_deref(), Some("<truncated>"));
            assert_eq!(
                ovo_ai::retry::is_retryable_assistant_error(&result),
                retryable,
                "cut at {cut}"
            );
        }
    }
    let echo = closed_event(
        &format!("event: error\ndata: busy {marker}+suffix"),
        &marker,
    )
    .await;
    assert_eq!(echo.error_message.as_deref(), Some("busy <redacted>"));
    let complete = closed_event("event: error\ndata: busy\n\n", &marker).await;
    assert_eq!(complete.error_message.as_deref(), Some("busy"));
    let tail = r#"{"type":"error","message":"busy"}"#;
    let result = closed_event(&format!("event: error\ndata: {tail}"), &marker).await;
    assert_eq!(result.error_message.as_deref(), Some(tail));
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_at_malformed_sse_eof() {
    let marker = format!("synthetic-parse-{}", std::process::id());
    let prefix = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"";
    let result = closed_event(&format!("{prefix}{marker}"), &marker).await;
    let error = result
        .error_message
        .unwrap_or_else(|| panic!("missing parse error"));
    assert!(error.starts_with("Could not parse Anthropic SSE event message_start:"));
    assert!(!error.contains("data=") && !error.contains("raw="));
    let complete = closed_event(&format!("{prefix}clean\n\n"), &marker).await;
    let control = complete
        .error_message
        .unwrap_or_else(|| panic!("missing control error"));
    assert!(control.contains("data=") && control.contains("raw=") && control.contains("clean"));
    let valid = closed_event(
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}",
        &marker,
    ).await;
    assert_eq!(valid.stop_reason, ovo_ai::types::content::StopReason::Stop);
}

#[tokio::test]
async fn anthropic_retry_error_redacts_effective_key_in_sse_error() {
    let marker = format!("synthetic-sse-{}", std::process::id());
    let start = serde_json::json!({"type":"message_start","message":{"id":format!("id-{marker}+suffix"),"model":format!("model-{marker}+suffix")}});
    let sse = format!(
        "event: message_start\ndata: {start}\n\nevent: error\ndata: busy {marker}+suffix\n\n"
    );
    let response = ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
    let result = anthropic_error(response, &marker, StrictTools::Off).await;
    assert_eq!(result.response_id.as_deref(), Some("id-<redacted>"));
    assert_eq!(result.response_model.as_deref(), Some("model-<redacted>"));
    assert_eq!(result.error_message.as_deref(), Some("busy <redacted>"));
}

#[tokio::test]
async fn strict_fallback_and_stream_failure_hide_the_effective_key() {
    let vectors = vector("vectors/ai/anthropic-request.json");
    let case = vectors["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|case| case["name"] == "strict-tools-prefer")
        .expect("strict tools");
    let context: Context = serde_json::from_value(case["context"].clone()).expect("context");
    let mut model: Model = serde_json::from_value(case["model"].clone()).expect("model");
    let marker = format!("OvoEffective{}", std::process::id());
    let escaped = marker.replacen('O', r"\u004f", 1);
    for (key, echo, expected) in [
        (marker.as_str(), marker.as_str(), "<redacted>"),
        (marker.as_str(), escaped.as_str(), "<redacted>"),
        ("type", "clean", "clean"),
    ] {
        let server = MockServer::start().await;
        model.base_url = server.uri();
        let mut options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
        options.base.api_key = Some(secrecy::SecretString::from("replaced"));
        options.base.headers =
            Some(std::iter::once(("x-api-key".to_owned(), Value::from(key))).collect());
        let rejection = format!(
            r#"{{"error":{{"type":"invalid_request_error","message":"Too many strict tools (21) {echo}"}}}}"#
        );
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-api-key", key))
            .respond_with(ResponseTemplate::new(400).set_body_raw(rejection, "application/json"))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-api-key", key))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(format!("event: error\ndata: denied {key}\n\n")),
            )
            .expect(1)
            .mount(&server)
            .await;
        let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
        let mut stream = api.stream_with(&model, normalize_context(&context), options);
        while let Some(event) = stream.next().await {
            let partial = stream.partial();
            assert!(!format!("{event:?} {partial:?}").contains(key));
            let encoded = ovo_ai::json::to_string(partial).expect("partial");
            // `type` is also the diagnostic's serialized discriminator.
            assert!(!encoded.contains(&marker));
            assert!(!encoded.contains(&format!("denied {key}")));
        }
        let result = stream.result().await;
        assert_eq!(server.received_requests().await.expect("requests").len(), 2);
        assert_eq!(result.error_message.as_deref(), Some("denied <redacted>"));
        let diagnostics = result.diagnostics.expect("fallback");
        assert_eq!(diagnostics.len(), 1);
        let diagnostic = &diagnostics[0];
        assert_eq!(diagnostic.kind, "anthropic_strict_tools_fallback");
        assert!(
            diagnostic
                .error
                .as_ref()
                .expect("rejection")
                .message
                .contains(&format!("Too many strict tools (21) {expected}"))
        );
    }
}

/// parity: AI-API-ANTHROPIC
#[tokio::test]
async fn anthropic_stream_replays_upstream_events() {
    let vectors = vector("vectors/ai/anthropic-stream.json");
    let pending = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    super::provider_retry::pending_success(&pending, &vectors).await;
    let context: Context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let server = super::provider_retry::serve(case, "/v1/messages", ("beta", "true")).await;
        let mut model: Model = serde_json::from_value(vectors["model"].clone())
            .unwrap_or_else(|e| panic!("model: {e}"));
        model.base_url = server.uri();
        if let Some(provider) = case.get("provider") {
            model.provider = serde_json::from_value(provider.clone())
                .unwrap_or_else(|e| panic!("{name}: provider: {e}"));
        }
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let api = match case["settings"]["claudeCodeToolNames"].as_bool() {
            Some(claude_code_tool_names) => {
                let mut settings =
                    ovo_ai::api::anthropic_messages::AnthropicMessagesSettings::default();
                settings.claude_code_tool_names = Some(claude_code_tool_names);
                AnthropicMessagesApi::with_settings(http, settings)
            }
            None => AnthropicMessagesApi::new(http),
        };
        let mut options = {
            let mut value = StreamOptions::default();
            value.api_key = Some(secrecy::SecretString::from(String::from(
                case["apiKey"].as_str().unwrap_or("sk-ant-api03-test"),
            )));
            value
        };
        let calls = super::provider_retry::observe(case, &mut options);
        let provider_events = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        {
            let captured = Arc::clone(&provider_events);
            options.on_provider_stream_event = Some(Arc::new(move |data, _model| {
                let captured = Arc::clone(&captured);
                let data = data.clone();
                Box::pin(async move {
                    captured
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(data);
                })
            }));
        }
        let case_context = if let Some(value) = case.get("context") {
            serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{name}: context: {e}"))
        } else {
            context.clone()
        };
        let mut anthropic_options = ovo_ai::api::anthropic_messages::AnthropicOptions::default();
        anthropic_options.base = options;
        anthropic_options.claude_code_tool_names = case["claudeCodeToolNames"].as_bool();
        let mut stream =
            api.stream_with(&model, normalize_context(&case_context), anthropic_options);
        let mut events = Vec::new();
        while let Some(event) =
            tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
                .await
                .unwrap_or_else(|_| panic!("{name}: provider stalled"))
        {
            events.push(recorded(&event, stream.partial()));
        }
        let message = Message::Assistant(Box::new(stream.result().await));
        let mut message: Value = ovo_ai::json::to_string(&message)
            .and_then(|text| ovo_ai::json::from_str(&text))
            .unwrap_or_else(|e| panic!("message: {e}"));
        if let Some(object) = message.as_object_mut() {
            object.shift_remove("timestamp");
            object.shift_remove("durationMs");
        }
        if let Some(Value::Array(diagnostics)) = message.get_mut("diagnostics") {
            for diagnostic in diagnostics {
                if let Some(object) = diagnostic.as_object_mut() {
                    object.shift_remove("timestamp");
                }
            }
        }
        let events = Value::Array(events);
        assert!(
            js_value_eq(&events, &case["events"]),
            "{name}: events\n  got:  {events}\n  want: {}",
            case["events"]
        );
        let provider_events = {
            let captured = provider_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Value::Array(captured.clone())
        };
        assert!(
            js_value_eq(&provider_events, &case["providerEvents"]),
            "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
            case["providerEvents"]
        );
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            Value::from(requests.len()),
            case["requestCount"],
            "{name}: request count"
        );
        let expected = case["responseCalls"].as_array().unwrap();
        assert_eq!(
            *calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            *expected,
            "{name}: response calls"
        );
        assert!(
            js_value_eq(&message, &case["message"]),
            "{name}: message\n  got:  {message}\n  want: {}",
            case["message"]
        );
    }
}
