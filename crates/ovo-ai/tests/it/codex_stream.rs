//! Replays the Codex SSE vectors through the production transport: scripted
//! error responses and chunked SSE bytes must produce pi's events, original
//! provider-event callbacks, response callbacks, retries, compressed requests
//! and final messages.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::api::openai_codex_responses::{OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::ChatApi;
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::transcript::{TranscriptContext, normalize_context};
use ovo_ai::types::content::{AssistantContentBlock, StopReason};
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::Model;
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::codex::token;

/// An event as the generator records it: terminal events keep type and
/// reason; `toolcall_start` keeps its push-time partial snapshot.
fn recorded(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("event: {e}"));
    match event {
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
            json!({ "type": value["type"], "reason": value["reason"] })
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

async fn serve(case: &Value) -> MockServer {
    let server = MockServer::start().await;
    let scripts = case["responses"].as_array().cloned().unwrap_or_default();
    for (index, script) in scripts.iter().enumerate() {
        let mut template = if let Some(status) = script["status"].as_u64() {
            ResponseTemplate::new(u16::try_from(status).unwrap_or(500)).set_body_raw(
                script["body"].as_str().unwrap_or_default(),
                "application/json",
            )
        } else {
            ResponseTemplate::new(200).set_body_raw(
                script["sse"].as_str().unwrap_or_default(),
                "text/event-stream",
            )
        };
        if let Some(headers) = script["headers"].as_object() {
            for (name, value) in headers {
                if let Some(value) = value.as_str() {
                    template = template.insert_header(name.as_str(), value);
                } else if let Some(values) = value.as_array() {
                    for part in values {
                        let part = part
                            .as_str()
                            .unwrap_or_else(|| panic!("expected string header {name}"));
                        template = template.append_header(name.as_str(), part);
                    }
                }
            }
        }
        if let Some(delay) = script["delayMs"].as_u64() {
            template = template.set_delay(std::time::Duration::from_millis(delay));
        }
        let mock = Mock::given(method("POST")).respond_with(template);
        // Every scripted response except the last is available once; the
        // last remains available so a retry bug is visible in the count.
        let mock = if index + 1 < scripts.len() {
            mock.up_to_n_times(1)
        } else {
            mock
        };
        mock.mount(&server).await;
    }
    server
}

struct Capture {
    provider_events: Arc<Mutex<Vec<Value>>>,
    provider_event_models: Arc<Mutex<Vec<Value>>>,
    responses: Arc<Mutex<Vec<Value>>>,
    payload_count: Arc<Mutex<usize>>,
}

fn stream_options(case: &Value, identity: &Value, account: &str) -> (StreamOptions, Capture) {
    let mut options = StreamOptions::default();
    options.transport = Some(ovo_ai::options::Transport::Sse);
    options.api_key = Some(secrecy::SecretString::from(token(account)));
    options.headers = case["options"]["headers"].as_object().cloned();
    options.max_retries = case["options"]["maxRetries"]
        .as_u64()
        .and_then(|count| u32::try_from(count).ok());
    options.max_retry_delay_ms = case["options"]["maxRetryDelayMs"].as_f64();
    options.timeout_ms = case["options"]["timeoutMs"].as_u64();
    options.identity =
        serde_json::from_value(identity.clone()).unwrap_or_else(|e| panic!("identity: {e}"));
    let signal = CancellationToken::new();
    if case["abort"].as_str() == Some("before") {
        signal.cancel();
    }
    let responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&responses);
        let cancel_on_response = case["abort"].as_str() == Some("on-response");
        let cancel_during_retry = case["abort"].as_str() == Some("during-retry-sleep");
        let token = signal.clone();
        options.on_response = Some(Arc::new(move |response, _model| {
            let captured = Arc::clone(&captured);
            let status = response.status;
            let mut headers = response.headers.clone();
            // Added by the loopback HTTP server, not by the scripted Fetch response.
            for name in ["date", "content-length", "transfer-encoding"] {
                headers.shift_remove(name);
            }
            let token = token.clone();
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(json!({"status": status, "headers": headers}));
                if cancel_on_response {
                    token.cancel();
                }
                if cancel_during_retry && status == 429 {
                    let cancel = token.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                        cancel.cancel();
                    });
                }
            })
        }));
    }
    let provider_events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let provider_event_models = Arc::new(Mutex::new(Vec::<Value>::new()));
    {
        let captured = Arc::clone(&provider_events);
        let captured_models = Arc::clone(&provider_event_models);
        options.on_provider_stream_event = Some(Arc::new(move |data, model| {
            let captured = Arc::clone(&captured);
            let captured_models = Arc::clone(&captured_models);
            let data = data.clone();
            let event_model = json!({
                "id": model.id,
                "provider": model.provider.as_str(),
                "api": model.api.as_str(),
            });
            Box::pin(async move {
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(data);
                captured_models
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(event_model);
            })
        }));
    }
    let payload_count = Arc::new(Mutex::new(0usize));
    {
        let captured = Arc::clone(&payload_count);
        options.on_payload = Some(Arc::new(move |_body, _model| {
            let captured = Arc::clone(&captured);
            Box::pin(async move {
                *captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                Ok(None)
            })
        }));
    }
    options.signal = Some(signal);
    (
        options,
        Capture {
            provider_events,
            provider_event_models,
            responses,
            payload_count,
        },
    )
}

fn final_message(message: AssistantMessage) -> Value {
    let message = Message::Assistant(Box::new(message));
    let mut value: Value = ovo_ai::json::to_string(&message)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|e| panic!("message: {e}"));
    if let Some(object) = value.as_object_mut() {
        object.shift_remove("timestamp");
        object.shift_remove("durationMs");
    }
    value
}

fn recorded_headers(request: &wiremock::Request) -> Map<String, Value> {
    let mut headers = Map::new();
    for name in request.headers.keys() {
        let name = name.as_str();
        if matches!(
            name,
            "accept-encoding" | "connection" | "content-length" | "host"
        ) {
            continue;
        }
        let values: Vec<String> = request
            .headers
            .get_all(name)
            .iter()
            .map(|value| value.as_bytes().iter().copied().map(char::from).collect())
            .collect();
        headers.insert(String::from(name), Value::from(values.join(",")));
    }
    headers
}

fn recorded_request(request: &wiremock::Request) -> Value {
    let path = request.url.query().map_or_else(
        || request.url.path().to_owned(),
        |query| format!("{}?{query}", request.url.path()),
    );
    let compressed = &request.body;
    let body = zstd::decode_all(&compressed[..]).unwrap_or_else(|e| panic!("zstd body: {e}"));
    json!({
        "method": request.method.as_str(),
        "path": path,
        "headers": Value::Object(recorded_headers(request)),
        "body": String::from_utf8(body).unwrap_or_else(|e| panic!("request utf8: {e}")),
    })
}

fn normalize_dynamic_message(name: &str, mut got: Value, mut want: Value) -> (Value, Value) {
    if name == "malformed-json-record" {
        for value in [&mut got, &mut want] {
            let error = value["errorMessage"].as_str().unwrap_or_default();
            assert!(
                error.starts_with("Invalid Codex SSE JSON: "),
                "{name}: malformed prefix: {error}"
            );
            value["errorMessage"] = Value::from("Invalid Codex SSE JSON: <engine>");
        }
    }
    if name == "usage-limit-plan-echo" {
        assert_eq!(
            want["errorMessage"], "You have hit your ChatGPT usage limit (mixed-marker plan).",
            "pi lowercases the unmasked plan"
        );
        want["errorMessage"] =
            Value::from("You have hit your ChatGPT usage limit (<redacted> plan).");
    }
    if let Some(mode) = name.strip_prefix("incomplete-header-") {
        assert_eq!(want["stopReason"], "length", "{name}: pi stop");
        assert_eq!(
            want["rawStopReason"], "incomplete.max_output_tokens",
            "{name}: pi raw reason"
        );
        want["rawStopReason"] =
            Value::from("incomplete.max_output_tokens".replace(mode, "<redacted>"));
    }
    if name == "retry-after-iso-date-over-cap"
        || (name.starts_with("retry-after-date-") && want["stopReason"] == "error")
    {
        for value in [&mut got, &mut want] {
            let error = value["errorMessage"].as_str().unwrap_or_default();
            let prefix = "Server requested ";
            let suffix = "s retry delay (max: 60s)";
            let seconds = error
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(suffix))
                .unwrap_or_else(|| panic!("{name}: retry-cap wording: {error}"));
            assert!(
                seconds.parse::<u64>().is_ok(),
                "{name}: retry-cap seconds: {error}"
            );
            value["errorMessage"] =
                Value::from("Server requested <seconds>s retry delay (max: 60s)");
        }
    }
    (got, want)
}

fn start_case_stream(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    context: TranscriptContext,
    case: &Value,
    base: StreamOptions,
    name: &str,
) -> AssistantStream {
    if case["simple"].as_bool() == Some(true) {
        let mut simple = SimpleStreamOptions::default();
        simple.base = base;
        simple.reasoning = case["options"].get("reasoning").map(|level| {
            serde_json::from_value(level.clone())
                .unwrap_or_else(|e| panic!("{name}: reasoning: {e}"))
        });
        api.stream_simple(model, context, simple)
    } else {
        let mut full = OpenAiCodexResponsesOptions::default();
        full.base = base;
        full.service_tier = case["options"].get("serviceTier").map(|tier| {
            serde_json::from_value(tier.clone())
                .unwrap_or_else(|e| panic!("{name}: serviceTier: {e}"))
        });
        full.reasoning_effort = case["options"].get("reasoningEffort").map(|effort| {
            serde_json::from_value(effort.clone())
                .unwrap_or_else(|e| panic!("{name}: reasoningEffort: {e}"))
        });
        full.reasoning_summary = case["options"].get("reasoningSummary").map(|summary| {
            serde_json::from_value(summary.clone())
                .unwrap_or_else(|e| panic!("{name}: reasoningSummary: {e}"))
        });
        full.text_verbosity = case["options"].get("textVerbosity").map(|verbosity| {
            serde_json::from_value(verbosity.clone())
                .unwrap_or_else(|e| panic!("{name}: textVerbosity: {e}"))
        });
        full.tool_choice = case["options"].get("toolChoice").map(|choice| {
            serde_json::from_value(choice.clone())
                .unwrap_or_else(|e| panic!("{name}: toolChoice: {e}"))
        });
        api.stream_with(model, context, full)
    }
}

fn assert_callback_replay(name: &str, case: &Value, capture: &Capture) {
    let provider_events = {
        let captured = capture
            .provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Value::Array(captured.clone())
    };
    assert!(
        js_value_eq(&provider_events, &case["providerEvents"]),
        "{name}: providerEvents\n  got:  {provider_events}\n  want: {}",
        case["providerEvents"]
    );
    let provider_event_models = {
        let captured = capture
            .provider_event_models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Value::Array(captured.clone())
    };
    assert!(
        js_value_eq(&provider_event_models, &case["providerEventModels"]),
        "{name}: providerEventModels\n  got:  {provider_event_models}\n  want: {}",
        case["providerEventModels"]
    );
    let responses = {
        let captured = capture
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Value::Array(captured.clone())
    };
    assert!(
        js_value_eq(&responses, &case["responseMetadata"]),
        "{name}: responseMetadata\n  got:  {responses}\n  want: {}",
        case["responseMetadata"]
    );
    let payload_count = *capture
        .payload_count
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        payload_count as u64,
        case["payloadCount"].as_u64().unwrap_or_default(),
        "{name}: payloadCount"
    );
}

async fn assert_request_replay(server: &MockServer, case: &Value, name: &str, account: &str) {
    let requests = server.received_requests().await.unwrap_or_default();
    assert_eq!(
        requests.len(),
        case["requestCount"].as_u64().unwrap_or_default() as usize,
        "{name}: requestCount"
    );
    let wanted_requests = case["requests"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        requests.len(),
        wanted_requests.len(),
        "{name}: request capture"
    );
    for (index, (request, wanted)) in requests.iter().zip(&wanted_requests).enumerate() {
        let mut wanted = wanted.clone();
        if wanted["headers"]["originator"] == "pi" {
            wanted["headers"]["originator"] = Value::from(ovo_ai::identity::OVO_PRODUCT);
        }
        let mut got = recorded_request(request);
        let headers = got["headers"].as_object().cloned().unwrap_or_default();
        assert_eq!(
            headers["authorization"].as_str(),
            Some(format!("Bearer {}", token(account))).as_deref(),
            "{name}: authorization"
        );
        assert_eq!(
            headers["chatgpt-account-id"].as_str(),
            Some(account),
            "{name}: account header"
        );
        if let Some(object) = got["headers"].as_object_mut() {
            object.shift_remove("authorization");
            object.shift_remove("chatgpt-account-id");
        }
        assert!(
            js_value_eq(&got, &wanted),
            "{name}: request {index}\n  got:  {got}\n  want: {wanted}"
        );
    }
}

async fn replay_case(http: &Arc<HttpClient>, identity: &Value, case: &Value, account: &str) {
    let name = case["name"].as_str().unwrap_or("?");
    let server = serve(case).await;
    let mut model: Model = serde_json::from_value(case["model"].clone())
        .unwrap_or_else(|e| panic!("{name}: model: {e}"));
    let base_path = url::Url::parse(&model.base_url)
        .unwrap_or_else(|e| panic!("{name}: baseUrl: {e}"))
        .path()
        .trim_end_matches('/')
        .to_owned();
    model.base_url = format!("{}{base_path}", server.uri());
    let context: Context = serde_json::from_value(case["context"].clone())
        .unwrap_or_else(|e| panic!("{name}: context: {e}"));
    let context = normalize_context(&context);
    let (base, capture) = stream_options(case, identity, account);
    let api = OpenAiCodexResponsesApi::new(Arc::clone(http));
    let mut stream = start_case_stream(&api, &model, context, case, base, name);
    let collect = async {
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(recorded(&event, stream.partial()));
        }
        let message = stream.result().await;
        if name == "usage-limit-plan-echo" {
            assert_private(&message, &["MiXeD-Marker", "mixed-marker"]);
        }
        (events, final_message(message))
    };
    let (events, got_message) = if name == "abort-during-retry-sleep" {
        tokio::time::timeout(std::time::Duration::from_millis(500), collect)
            .await
            .unwrap_or_else(|_| panic!("{name}: cancellation slept through the server delay"))
    } else {
        collect.await
    };
    assert_request_replay(&server, case, name, account).await;
    let events = Value::Array(events);
    assert!(
        js_value_eq(&events, &case["events"]),
        "{name}: events\n  got:  {events}\n  want: {}",
        case["events"]
    );
    assert_callback_replay(name, case, &capture);
    let (got_message, want_message) =
        normalize_dynamic_message(name, got_message, case["message"].clone());
    assert!(
        js_value_eq(&got_message, &want_message),
        "{name}: message\n  got:  {got_message}\n  want: {want_message}"
    );
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_sse_replays_upstream_events() {
    let vectors = vector("vectors/ai/codex-stream.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    let account = vectors["account"].as_str().unwrap_or("synthetic");
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    for case in &cases {
        replay_case(&http, &vectors["identity"], case, account).await;
    }
}

/// Provider-controlled denial text is untrusted: echoes of the bearer token,
/// routing account and custom headers are redacted before the error is stored.
#[tokio::test]
async fn codex_denial_redacts_token_account_and_header_echoes() {
    use wiremock::matchers::path;

    let account = "denial-account";
    let access = token(account);
    let header_secret = "denial-header-secret";
    let echoed = format!("denied Bearer {access}; account {account}; header {header_secret}");
    for denial in [
        echoed,
        format!(
            "{}{header_secret}",
            "a".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - 10)
        ),
    ] {
        let oversized = denial.len() > ovo_ai::http::client::MAX_ERROR_BODY_BYTES;
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/codex/responses"))
            .respond_with(ResponseTemplate::new(403).set_body_string(denial))
            .mount(&server)
            .await;
        let vectors = vector("vectors/ai/codex-stream.json");
        let case = &vectors["cases"][0];
        let mut model: Model =
            serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
        model.base_url = server.uri();
        let context: Context = serde_json::from_value(case["context"].clone())
            .unwrap_or_else(|e| panic!("context: {e}"));
        let mut base = StreamOptions::default();
        base.transport = Some(ovo_ai::options::Transport::Sse);
        base.api_key = Some(secrecy::SecretString::from(access.clone()));
        base.headers = Some(
            json!({"x-denial-secret": header_secret})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        base.max_retries = Some(0);
        let mut full = OpenAiCodexResponsesOptions::default();
        full.base = base;
        let api =
            OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let message = api
            .stream_with(&model, normalize_context(&context), full)
            .result()
            .await;
        assert_private(
            &message,
            &[&access, account, header_secret, &header_secret[..10]],
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        let error = message.error_message.unwrap_or_default();
        assert_eq!(message.stop_reason, StopReason::Error);
        if oversized {
            assert_eq!(error, "response body exceeded 65536 bytes");
        } else {
            assert!(
                error.contains("<redacted>"),
                "error was not redacted: {error}"
            );
        }
    }
}

#[derive(Clone, Copy)]
enum BlockedHook {
    Payload,
    Response,
    ProviderEvent,
}

impl BlockedHook {
    const fn name(self) -> &'static str {
        match self {
            Self::Payload => "payload",
            Self::Response => "response",
            Self::ProviderEvent => "provider-event",
        }
    }
}

/// Hooks can wait on a full downstream channel. Cancellation must drop each
/// pending wait instead of leaving the producer without exactly one terminal.
async fn assert_blocked_hook_cancellable(kind: BlockedHook) {
    let vectors = vector("vectors/ai/codex-stream.json");
    let case = vectors["cases"]
        .as_array()
        .and_then(|cases| {
            cases
                .iter()
                .find(|case| case["name"].as_str() == Some("text-usage-end-turn"))
        })
        .unwrap_or_else(|| panic!("missing text case"));
    let server = serve(case).await;
    let mut model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = server.uri();
    let context: Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let signal = CancellationToken::new();
    let entered = Arc::new(tokio::sync::Notify::new());
    let mut base = StreamOptions::default();
    base.transport = Some(ovo_ai::options::Transport::Sse);
    base.api_key = Some(secrecy::SecretString::from(token("blocked-hook")));
    base.max_retries = Some(0);
    base.signal = Some(signal.clone());
    match kind {
        BlockedHook::Payload => {
            let hook_entered = Arc::clone(&entered);
            base.on_payload = Some(Arc::new(move |_body, _model| {
                let hook_entered = Arc::clone(&hook_entered);
                Box::pin(async move {
                    hook_entered.notify_one();
                    std::future::pending().await
                })
            }));
        }
        BlockedHook::Response => {
            let hook_entered = Arc::clone(&entered);
            base.on_response = Some(Arc::new(move |_response, _model| {
                let hook_entered = Arc::clone(&hook_entered);
                Box::pin(async move {
                    hook_entered.notify_one();
                    std::future::pending::<()>().await;
                })
            }));
        }
        BlockedHook::ProviderEvent => {
            let hook_entered = Arc::clone(&entered);
            base.on_provider_stream_event = Some(Arc::new(move |_event, _model| {
                let hook_entered = Arc::clone(&hook_entered);
                Box::pin(async move {
                    hook_entered.notify_one();
                    std::future::pending::<()>().await;
                })
            }));
        }
    }
    let mut full = OpenAiCodexResponsesOptions::default();
    full.base = base;
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream_with(&model, normalize_context(&context), full);
    tokio::time::timeout(std::time::Duration::from_secs(1), entered.notified())
        .await
        .unwrap_or_else(|_| panic!("{} hook did not start", kind.name()));
    signal.cancel();
    let saw_aborted = tokio::time::timeout(std::time::Duration::from_millis(500), async {
        let mut saw_aborted = false;
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::Error { reason, .. } => {
                    assert!(!saw_aborted, "{}: second terminal", kind.name());
                    assert_eq!(
                        reason,
                        ovo_ai::stream::ErrorReason::Aborted,
                        "{}: terminal was not an abort",
                        kind.name()
                    );
                    saw_aborted = true;
                }
                AssistantMessageEvent::Done { .. } => {
                    panic!("{}: unexpected done terminal", kind.name());
                }
                _ => {}
            }
        }
        saw_aborted
    })
    .await
    .unwrap_or_else(|_| panic!("{} hook survived cancellation", kind.name()));
    assert!(saw_aborted, "{}: no terminal", kind.name());
}

#[tokio::test]
async fn codex_blocked_hooks_are_cancellable() {
    for kind in [
        BlockedHook::Payload,
        BlockedHook::Response,
        BlockedHook::ProviderEvent,
    ] {
        assert_blocked_hook_cancellable(kind).await;
    }
}

fn assert_private(message: &AssistantMessage, markers: &[&str]) {
    let serialized = ovo_ai::json::to_string(message).unwrap_or_else(|e| panic!("message: {e}"));
    let debug = format!("{message:?}");
    for marker in markers {
        assert!(!serialized.contains(marker), "serialized diagnostic leaked");
        assert!(!debug.contains(marker), "Debug diagnostic leaked");
    }
}

async fn serve_events(events: &[Value]) -> MockServer {
    use std::fmt::Write;

    let mut sse = String::new();
    for event in events {
        writeln!(sse, "data: {event}\n").unwrap_or_else(|e| panic!("sse: {e}"));
    }
    serve(&json!({"responses":[{"sse":sse}]})).await
}

async fn check_diagnostics(
    events: &[Value],
    account: &str,
    header: &str,
    expected_id: &str,
) -> AssistantMessage {
    let server = serve_events(events).await;
    let (model, context, mut base, capture) = fixture(server.uri(), account);
    base.headers = Some(Map::from_iter([(
        "x-diagnostic".into(),
        Value::from(header),
    )]));
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream(&model, normalize_context(&context), base);
    let access = token(account);
    let markers = [access.as_str(), account, header];
    while let Some(event) = stream.next().await {
        assert_private(stream.partial(), &markers);
        if matches!(event, AssistantMessageEvent::TextStart { .. }) {
            assert_eq!(
                stream.partial().response_id.as_deref(),
                Some("created-<redacted>"),
                "first text partial must have the sanitized created ID"
            );
        }
    }
    let message = stream.result().await;
    assert_private(&message, &markers);
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "failed or incomplete response"
    );
    assert_eq!(
        message.response_id.as_deref(),
        Some(expected_id),
        "final sanitized response ID"
    );
    assert_eq!(
        *capture
            .provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        events,
        "each original event must reach the hook once in order"
    );
    let requests = server
        .received_requests()
        .await
        .unwrap_or_else(|| panic!("request recording disabled"));
    assert_eq!(requests.len(), 1, "streamed failures cannot retry");
    assert_eq!(
        requests[0].headers["x-diagnostic"], header,
        "effective custom header"
    );
    assert_eq!(
        requests[0].headers["chatgpt-account-id"], account,
        "effective routing account"
    );
    assert_eq!(
        requests[0].headers["authorization"],
        format!("Bearer {access}"),
        "effective bearer credential"
    );
    message
}

fn fixture(url: String, account: &str) -> (Model, Context, StreamOptions, Capture) {
    let vectors = vector("vectors/ai/codex-stream.json");
    let case = &vectors["cases"][0];
    let mut model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = url;
    let context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let (options, capture) = stream_options(case, &vectors["identity"], account);
    (model, context, options, capture)
}

#[tokio::test]
async fn codex_plan_masking_preserves_recovery_classification() {
    for (plan, marker, retryable) in [
        ("Overloaded BiLLing", "BiLLing", false),
        ("Overloaded", "Overloaded", true),
    ] {
        let body = json!({"error":{"plan_type":plan}}).to_string();
        let server = serve(&json!({"responses":[{"status":429,"body":body}]})).await;
        let api =
            OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        for secret in [None, Some(marker)] {
            let (model, context, mut base, _) = fixture(server.uri(), "plan-account");
            base.headers = secret.map(|s| Map::from_iter([("x-secret".into(), Value::from(s))]));
            let message = api
                .stream(&model, normalize_context(&context), base)
                .result()
                .await;
            assert_eq!(message.stop_reason, StopReason::Error);
            if let Some(secret) = secret {
                assert_private(&message, &[secret, &secret.to_lowercase()]);
            }
            assert_eq!(
                ovo_ai::retry::is_retryable_assistant_error(&message),
                retryable,
                "masking must not change recovery"
            );
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }
}

async fn replay_body(
    api: &OpenAiCodexResponsesApi,
    model: &Model,
    mut context: Context,
    base: StreamOptions,
    message: AssistantMessage,
) -> String {
    context.messages.push(Message::Assistant(Box::new(message)));
    let mut options = OpenAiCodexResponsesOptions::default();
    options.base = base;
    let request = api
        .prepare(model, &normalize_context(&context), &options)
        .await
        .unwrap_or_else(|e| panic!("replay: {e}"));
    String::from_utf8(request.body).unwrap_or_else(|e| panic!("request: {e}"))
}

async fn assert_replay_hooks(capture: &Capture, server: &MockServer, events: &[Value]) {
    assert_eq!(
        *capture
            .provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        events,
        "original replay hook order"
    );
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        1,
        "no replay retries"
    );
}

async fn check_tool_replay(
    events: &[Value],
    marker: &str,
    expected: StopReason,
) -> AssistantMessage {
    let server = serve_events(events).await;
    let (model, context, mut base, capture) = fixture(server.uri(), "TEST_MARKER");
    base.headers = Some(Map::from_iter([(
        "x-private".into(),
        Value::from("CUSTOM_MARKER"),
    )]));
    base.max_retries = Some(1);
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream(&model, normalize_context(&context), base.clone());
    while let Some(event) = stream.next().await {
        assert_private(stream.partial(), &[marker]);
        assert!(
            !format!("{event:?}").contains(marker),
            "tool event leaked metadata"
        );
    }
    let message = stream.result().await;
    assert_private(&message, &[marker]);
    assert_eq!(message.stop_reason, expected, "tool result");
    assert_replay_hooks(&capture, &server, events).await;
    let replay = replay_body(&api, &model, context, base, message.clone()).await;
    assert!(
        !replay.contains(marker) && !replay.contains("<redacted>"),
        "contaminated tool replay"
    );
    if expected == StopReason::ToolUse {
        assert!(
            replay.contains("call_1") && replay.contains("read"),
            "lost callable identity"
        );
    }
    message
}

#[tokio::test]
async fn codex_tool_replay_checks_added_and_done() {
    for (kind, id) in [("function_call", "fc_1"), ("custom_tool_call", "ctc_1")] {
        let clean = json!({"type":kind,"name":"read","call_id":"call_1","id":id,
            "namespace":"clean","arguments":"{}","input":"hi"});
        let added = |item: &Value| json!({"type":"response.output_item.added","item":item});
        let done = |item: &Value| json!({"type":"response.output_item.done","item":item});
        let terminal = json!({"type":"response.done","response":{"status":"completed"}});
        let failed = json!({"type":"response.failed"});
        for field in ["id", "namespace", "call_id", "name"] {
            let marker = match field {
                "name" => token("TEST_MARKER"),
                "call_id" => "CUSTOM_MARKER".into(),
                _ => "TEST_MARKER".into(),
            };
            let mut echo = clean.clone();
            echo[field] = Value::from(format!("{id}_{marker}"));
            if matches!(field, "name" | "call_id") {
                for events in [
                    vec![added(&echo)],
                    vec![done(&echo)],
                    vec![added(&clean), done(&echo)],
                ] {
                    let result = check_tool_replay(&events, &marker, StopReason::Error).await;
                    assert_eq!(
                        result.content.len(),
                        events.len() - 1,
                        "unsafe identity was published"
                    );
                    assert_eq!(
                        result.error_message.as_deref(),
                        Some("Unsafe Codex tool call identifier"),
                        "reject at the offending event, not EOF"
                    );
                }
                continue;
            }
            for events in [
                vec![added(&echo), done(&echo), terminal.clone()],
                vec![done(&echo), terminal.clone()],
                vec![added(&echo), failed.clone()],
                vec![added(&clean), done(&echo), terminal.clone()],
            ] {
                let expected = if events.last() == Some(&failed) {
                    StopReason::Error
                } else {
                    StopReason::ToolUse
                };
                let result = check_tool_replay(&events, &marker, expected).await;
                let [AssistantContentBlock::ToolCall(call)] = result.content.as_slice() else {
                    panic!("missing call")
                };
                let keep_id = field != "id" || events[0] == added(&clean);
                assert_eq!(
                    call.id,
                    if keep_id {
                        format!("call_1|{id}")
                    } else {
                        "call_1".into()
                    }
                );
                assert_eq!(
                    call.namespace.as_deref(),
                    (field != "namespace").then_some("clean")
                );
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Echo {
    Clean,
    Message,
    Reasoning,
    Backfill,
}

fn replay_events(marker: &str, echo: Echo, status: &str) -> [Value; 3] {
    let id = if echo == Echo::Message {
        marker
    } else {
        "msg_clean"
    };
    let metadata = if echo == Echo::Reasoning {
        marker
    } else {
        "clean"
    };
    let encrypted = if echo == Echo::Backfill {
        marker
    } else {
        "encrypted-clean"
    };
    [
        json!({"type":"response.output_item.done","item":{"type":"message","id":id,
            "content":[{"type":"output_text","text":"visible"}]}}),
        json!({"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_clean",
            "metadata":{"nested":metadata},"summary":[{"text":"thought"}]}}),
        json!({"type":"response.done","response":{"status":status,"output":[
            {"type":"reasoning","id":"rs_clean","encrypted_content":encrypted},
            {"type":"reasoning","id":"rs_clean","encrypted_content":"later"}
        ]}}),
    ]
}

async fn check_replay(account: &str, header: &str, marker: &str, echo: Echo, status: &str) {
    let events = replay_events(marker, echo, status);
    let server = serve_events(&events).await;
    let (model, context, mut base, capture) = fixture(server.uri(), account);
    base.headers = Some(Map::from_iter([("x-private".into(), Value::from(header))]));
    base.max_retries = Some(1);
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream(&model, normalize_context(&context), base.clone());
    while let Some(event) = stream.next().await {
        assert_private(stream.partial(), &[marker]);
        if matches!(event, AssistantMessageEvent::ThinkingEnd { .. }) {
            let AssistantContentBlock::Thinking(block) = &stream.partial().content[1] else {
                panic!("missing thinking")
            };
            assert_eq!(
                block.thinking_signature.is_some(),
                echo != Echo::Reasoning,
                "signature at thinking end"
            );
        }
    }
    let message = stream.result().await;
    assert_private(&message, &[marker]);
    assert_eq!(
        message.stop_reason,
        if status == "completed" {
            StopReason::Stop
        } else {
            StopReason::Error
        },
        "classification before filtering"
    );
    assert_replay_hooks(&capture, &server, &events).await;
    assert_signatures(&message, echo);
    let body = replay_body(&api, &model, context, base, message).await;
    assert!(
        !body.contains(marker) && !body.contains("<redacted>") && !body.contains("later"),
        "contaminated metadata replayed"
    );
    if status == "completed" {
        assert_eq!(
            body.contains("msg_clean"),
            echo != Echo::Message,
            "text ID replay"
        );
        assert_eq!(
            body.contains("encrypted-clean"),
            matches!(echo, Echo::Clean | Echo::Message),
            "encrypted replay"
        );
    }
}

fn assert_signatures(message: &AssistantMessage, echo: Echo) {
    let [
        AssistantContentBlock::Text(text),
        AssistantContentBlock::Thinking(thinking),
    ] = message.content.as_slice()
    else {
        panic!("missing visible blocks")
    };
    assert_eq!(text.text, "visible", "model text survives");
    assert_eq!(thinking.thinking, "thought", "model thinking survives");
    assert_eq!(
        text.text_signature.is_some(),
        echo != Echo::Message,
        "text signature"
    );
    let keep_reasoning = matches!(echo, Echo::Clean | Echo::Message);
    assert_eq!(
        thinking.thinking_signature.is_some(),
        keep_reasoning,
        "signature after backfill"
    );
}

#[tokio::test]
async fn codex_terminal_diagnostics_redact_token_account_and_header_echoes() {
    for index in 0..3 {
        let account = format!("account-{index}-synthetic");
        let header = format!("header-{index}-synthetic");
        let access = token(&account);
        let marker = [&access, &account, &header][index];
        for echo in [Echo::Clean, Echo::Message, Echo::Reasoning, Echo::Backfill] {
            for status in ["completed", "failed"] {
                check_replay(&account, &header, marker, echo, status).await;
            }
        }
        let created =
            json!({"type":"response.created","response":{"id":format!("created-{marker}")}});
        let added = json!({"type":"response.output_item.added","output_index":0,
            "item":{"type":"message","id":"msg_1","content":[]}});
        let failed = json!({"type":"response.failed","response":{"error":{"message":marker}}});
        let fallback = json!({"type":"error","detail":marker});
        for events in [
            vec![created.clone(), failed],
            vec![created.clone(), added.clone(), fallback],
            vec![created.clone(), added.clone()],
        ] {
            let message = check_diagnostics(&events, &account, &header, "created-<redacted>").await;
            if events.last() != Some(&added) {
                assert!(message.error_message.unwrap().contains("<redacted>"));
            }
        }
        for kind in ["response.done", "response.completed", "response.incomplete"] {
            let terminal = json!({"type":kind,"response":{
                "id":format!("terminal-{marker}"),"status":"incomplete",
                "incomplete_details":{"reason":format!("unknown-{marker}")}
            }});
            let message = check_diagnostics(
                &[created.clone(), added.clone(), terminal],
                &account,
                &header,
                "terminal-<redacted>",
            )
            .await;
            assert_eq!(
                message.raw_stop_reason.as_deref(),
                Some("incomplete.unknown-<redacted>")
            );
            assert_eq!(
                message.error_message.as_deref(),
                Some("Response incomplete: unknown-<redacted>")
            );
        }
    }
}

/// A connection failure before headers ends once in-band; no start event is
/// invented for a response that never arrived.
#[tokio::test]
async fn codex_offline_ends_with_one_error_terminal() {
    let vectors = vector("vectors/ai/codex-stream.json");
    let case = &vectors["cases"][0];
    let mut model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = String::from("http://127.0.0.1:0");
    let context: Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let mut base = StreamOptions::default();
    base.api_key = Some(secrecy::SecretString::from(token("offline")));
    base.max_retries = Some(0);
    let mut full = OpenAiCodexResponsesOptions::default();
    full.base = base;
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream_with(&model, normalize_context(&context), full);
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Error { .. })
    ));
    assert!(stream.next().await.is_none(), "offline emitted twice");
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert!(
        message
            .error_message
            .as_deref()
            .is_some_and(|error| !error.is_empty()),
        "offline error is empty"
    );
}

#[tokio::test]
async fn codex_denial_body_boundaries() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    const CAP: usize = 65_536;
    for len in [CAP - 1, CAP, CAP + 1] {
        let body = r#"{"error":{"message":"selected"}}"#;
        let padded = format!("{body}{}", " ".repeat(len - body.len()));
        let server = serve(&json!({"responses":[{"status":403,"body":padded}]})).await;
        let (model, context, options, _) = fixture(server.uri(), "boundary");
        let api =
            OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let message = api
            .stream(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(message.stop_reason, StopReason::Error);
        assert_eq!(
            message.error_message.as_deref(),
            Some(if len > CAP {
                "response body exceeded 65536 bytes"
            } else {
                "selected"
            })
        );
    }
    for (len, cancel) in [(CAP - 1, false), (CAP, false), (CAP, true)] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (model, context, mut options, _) = fixture(
            format!("http://{}", listener.local_addr().unwrap()),
            "boundary",
        );
        let headers = Arc::new(tokio::sync::Notify::new());
        let received = Arc::clone(&headers);
        options.on_response = Some(Arc::new(move |_, _| {
            received.notify_one();
            Box::pin(std::future::ready(()))
        }));
        let signal = options.signal.clone().unwrap();
        let api =
            OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let stream = api.stream(&model, normalize_context(&context), options);
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.read_exact(&mut [0; 4]).await.unwrap();
        let head = format!(
            "HTTP/1.1 403 Forbidden\r\nContent-Length: {}\r\n\r\n",
            len + 1
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&vec![b'x'; len]).await.unwrap();
        if cancel {
            tokio::time::timeout(std::time::Duration::from_secs(3), headers.notified())
                .await
                .unwrap();
            signal.cancel();
        } else {
            socket.shutdown().await.unwrap();
        }
        let message = tokio::time::timeout(std::time::Duration::from_secs(3), stream.result())
            .await
            .unwrap();
        assert_private(&message, &["xxxx"]);
        if cancel {
            assert_eq!(message.stop_reason, StopReason::Aborted);
        } else {
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .unwrap()
                    .starts_with("HTTP request failed")
            );
        }
    }
}

#[tokio::test]
async fn codex_sse_limits_cumulative_bytes() {
    const CAP: usize = 16 * 1024 * 1024;
    let start =
        "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\"}}\n\n";
    let delta = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"a\"}\n\n";
    let terminal = "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"accepted\",\"status\":\"completed\"}}\n\n";
    for count in [1, 4096] {
        let prefix = format!("{start}{}", delta.repeat(count));
        let pad = CAP - prefix.len() - terminal.len();
        let heartbeat = format!(":{}\r\n\r\n\n", "x".repeat(1018));
        let padding = format!(
            "{}{}",
            heartbeat.repeat(pad / 1024),
            "\n".repeat(pad % 1024)
        );
        for extra in ["", "\n"] {
            let body = format!("{prefix}{padding}{extra}{terminal}trailing");
            for split in [CAP - terminal.len() / 2, CAP] {
                tokio::time::timeout(
                    std::time::Duration::from_secs(15),
                    check_limit(&body, split, count, extra.is_empty()),
                )
                .await
                .unwrap()
                .unwrap();
            }
        }
    }
}

async fn check_limit(
    body: &str,
    split: usize,
    count: usize,
    accepted: bool,
) -> std::io::Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let (model, context, mut options, capture) =
        fixture(format!("http://{}", listener.local_addr()?), "budget");
    options.max_retries = Some(1);
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream(&model, normalize_context(&context), options);
    let (mut socket, _) = listener.accept().await?;
    socket.read_exact(&mut [0; 4]).await?;
    let write = async {
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .await?;
        let chunks: [&[u8]; 2] = body.as_bytes().split_at(split).into();
        for chunk in chunks {
            socket
                .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                .await?;
            socket.write_all(chunk).await?;
            socket.write_all(b"\r\n").await?;
        }
        socket.write_all(b"0\r\n\r\n").await
    };
    let read = async {
        let mut terminals = 0;
        let mut deltas = 0;
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::Error { .. } | AssistantMessageEvent::Done { .. } => {
                    terminals += 1;
                }
                AssistantMessageEvent::TextDelta { .. } => deltas += 1,
                _ => {}
            }
        }
        assert_eq!((terminals, deltas), (1, count), "terminal and delta counts");
        Ok(stream.result().await)
    };
    let ((), message) = tokio::select! {
        _ = listener.accept() => return Err(std::io::Error::other("retried after starting the stream")),
        result = async { tokio::try_join!(write, read) } => result?,
    };
    assert_eq!(
        capture
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1,
        "one POST"
    );
    assert_eq!(
        capture
            .provider_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1 + count + usize::from(accepted),
        "cut record must not reach the hook"
    );
    assert!(
        matches!(&message.content[..], [AssistantContentBlock::Text(text)] if text.text == "a".repeat(count)),
        "accepted prefix must survive"
    );
    if accepted {
        assert_eq!(
            message.stop_reason,
            StopReason::Stop,
            "terminal exactly at budget"
        );
        assert_eq!(
            message.response_id.as_deref(),
            Some("accepted"),
            "terminal ID"
        );
    } else {
        assert_eq!(message.stop_reason, StopReason::Error, "overflow");
        assert!(
            message
                .error_message
                .is_some_and(|error| error.contains("16777216")),
            "missing cumulative limit"
        );
        assert!(message.response_id.is_none(), "cut terminal was applied");
    }
    Ok(())
}

/// The vector body is framed byte-by-byte around a split emoji: HTTP chunk
/// boundaries cannot corrupt UTF-8 or multi-line SSE data.
#[tokio::test]
async fn codex_sse_handles_chunked_split_utf8() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let vectors = vector("vectors/ai/codex-stream.json");
    let case = vectors["cases"]
        .as_array()
        .and_then(|cases| {
            cases
                .iter()
                .find(|case| case["name"].as_str() == Some("multi-line-data-and-utf8"))
        })
        .unwrap_or_else(|| panic!("missing multi-line case"));
    let body = case["responses"][0]["sse"]
        .as_str()
        .unwrap_or_else(|| panic!("missing sse"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let mut model: Model =
        serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = format!(
        "http://{}",
        listener
            .local_addr()
            .unwrap_or_else(|e| panic!("addr: {e}"))
    );
    let context: Context =
        serde_json::from_value(case["context"].clone()).unwrap_or_else(|e| panic!("context: {e}"));
    let mut base = StreamOptions::default();
    base.transport = Some(ovo_ai::options::Transport::Sse);
    base.api_key = Some(secrecy::SecretString::from(token("chunks")));
    base.max_retries = Some(0);
    let mut full = OpenAiCodexResponsesOptions::default();
    full.base = base;
    let api = OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
    let mut stream = api.stream_with(&model, normalize_context(&context), full);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let (mut socket, _) = listener.accept().await.unwrap_or_else(|e| panic!("accept: {e}"));
        socket
            .read_exact(&mut [0; 4])
            .await
            .unwrap_or_else(|e| panic!("request head: {e}"));
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            )
            .await
            .unwrap_or_else(|e| panic!("response head: {e}"));
        // HTTP chunks force a split inside the emoji even when TCP coalesces writes.
        let split = body.find('🦀').unwrap_or_else(|| panic!("missing emoji")) + 1;
        let (first, second) = body.as_bytes().split_at(split);
        let parts: [&[u8]; 2] = (first, second).into();
        for part in parts {
            socket
                .write_all(format!("{:x}\r\n", part.len()).as_bytes())
                .await
                .unwrap_or_else(|e| panic!("chunk size: {e}"));
            socket
                .write_all(part)
                .await
                .unwrap_or_else(|e| panic!("chunk: {e}"));
            socket
                .write_all(b"\r\n")
                .await
                .unwrap_or_else(|e| panic!("chunk end: {e}"));
        }
        socket
            .write_all(b"0\r\n\r\n")
            .await
            .unwrap_or_else(|e| panic!("terminal chunk: {e}"));
        while stream.next().await.is_some() {}
        let message = stream.result().await;
        assert_eq!(message.stop_reason, StopReason::Stop);
        assert_eq!(
            message.content.first().and_then(|block| match block {
                AssistantContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            }),
            Some("héllo 🦀")
        );
    })
    .await
    .unwrap_or_else(|_| panic!("chunked exchange timed out"));
}
