//! Local HTTP attempts and response callbacks for the pi retry replays.

use std::sync::{Arc, Mutex, PoisonError};

use futures::StreamExt;
use ovo_ai::options::StreamOptions;
use ovo_ai::stream::AssistantStream;
use ovo_ai::types::message::{AssistantMessage, Message};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn script_text(value: &Value) -> &str {
    value
        .as_str()
        .unwrap_or_else(|| panic!("expected a string in the response script"))
}

pub(super) async fn serve(case: &Value, route: &str, query: (&str, &str)) -> MockServer {
    let server = MockServer::start().await;
    if case["abort"] == "before" {
        return server;
    }
    let scripts = case["responses"]
        .as_array()
        .map_or_else(|| std::slice::from_ref(case), Vec::as_slice);
    for (index, script) in scripts.iter().enumerate() {
        let mut template = if let Some(status) = script.get("status") {
            ResponseTemplate::new(
                serde_json::from_value::<u16>(status.clone())
                    .unwrap_or_else(|e| panic!("status: {e}")),
            )
            .set_body_raw(script_text(&script["body"]), "application/json")
        } else {
            ResponseTemplate::new(200)
                .set_body_raw(script_text(&script["sse"]), "text/event-stream")
        };
        if let Some(headers) = script["headers"].as_object() {
            for (name, value) in headers {
                template = template.insert_header(name.as_str(), script_text(value));
            }
        }
        let mock = Mock::given(method("POST"))
            .and(path(route))
            .and(query_param(query.0, query.1))
            .respond_with(template);
        if index + 1 < scripts.len() {
            mock.up_to_n_times(1).mount(&server).await;
        } else {
            mock.mount(&server).await;
        }
    }
    server
}

pub(super) fn observe(case: &Value, options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let signal = CancellationToken::new();
    if case["abort"] == "before" {
        signal.cancel();
    }
    options.signal = Some(signal.clone());
    options.max_retries = serde_json::from_value(case["maxRetries"].clone())
        .unwrap_or_else(|e| panic!("maxRetries: {e}"));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&calls);
    let cancel = case["abort"] == "on-response";
    options.on_response = Some(Arc::new(move |response, _| {
        let mut headers = response.headers.clone();
        // Wiremock supplies transport headers absent from the mock fetch.
        if headers.contains_key("content-type") {
            headers.shift_remove("date");
            headers.shift_remove("content-length");
        }
        captured
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(json!({"status": response.status, "headers": headers}));
        if cancel {
            signal.cancel();
        }
        Box::pin(async {})
    }));
    calls
}

pub(super) fn capture_callbacks(options: &mut StreamOptions) -> Arc<Mutex<Vec<Value>>> {
    let values = Arc::new(Mutex::new(Vec::new()));
    let responses = Arc::clone(&values);
    options.on_response = Some(Arc::new(move |response, _| {
        responses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(json!({"status": response.status, "headers": response.headers}));
        Box::pin(async {})
    }));
    let events = Arc::clone(&values);
    options.on_provider_stream_event = Some(Arc::new(move |event, _| {
        events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event.clone());
        Box::pin(async {})
    }));
    values
}

/// Slide the HTTP body limit across every byte of both credential suffixes.
pub(super) fn cut_echoes(marker: &str) -> impl Iterator<Item = String> {
    ["+suffix", "%2Bsuffix"]
        .into_iter()
        .flat_map(move |suffix| {
            (0..suffix.len()).map(move |cut| {
                let padding =
                    "x".repeat(ovo_ai::http::client::MAX_ERROR_BODY_BYTES - marker.len() - cut);
                format!("{padding}{marker}{suffix}")
            })
        })
}

pub(super) async fn private_result(
    mut stream: AssistantStream,
    markers: &[&str],
    callbacks: &Mutex<Vec<Value>>,
) -> AssistantMessage {
    let check = |text: &str| {
        assert!(
            markers.iter().all(|marker| !text.contains(marker)),
            "credential in provider output"
        );
    };
    let check_message = |message: &AssistantMessage| {
        check(&format!("{message:?}"));
        check(
            &ovo_ai::json::to_string(&Message::Assistant(Box::new(message.clone())))
                .unwrap_or_else(|e| panic!("serialization: {e}")),
        );
    };
    while let Some(event) = stream.next().await {
        check(&format!("{event:?}"));
        check(&ovo_ai::json::to_string(&event).unwrap_or_else(|e| panic!("serialization: {e}")));
        check_message(stream.partial());
    }
    let result = stream.result().await;
    check_message(&result);
    let calls = callbacks.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(!calls.is_empty(), "no response callback");
    check(&format!("{calls:?}"));
    check(&ovo_ai::json::to_string(&*calls).unwrap_or_else(|e| panic!("serialization: {e}")));
    result
}
