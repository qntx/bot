// Ported from earendil-works/pi packages/ai/test/faux-provider.test.ts (MIT).
//! `faux-provider.test.ts` — the scripted provider's queue, usage
//! estimation, cache simulation, chunked streaming, pacing and aborts.

#![allow(
    unused_crate_dependencies,
    reason = "test binaries only use part of the dependency set"
)]
#![allow(clippy::panic, reason = "integration tests fail by panicking")]
#![allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unnecessary_cast,
    clippy::option_if_let_else,
    clippy::excessive_nesting,
    reason = "scripted fixtures index fixed-shape data"
)]
#![allow(
    clippy::tests_outside_test_module,
    reason = "integration test files are test modules"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::auth::resolve::ApiKeyAuth;
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{ApiKeyCredential, AuthResult, Credential, ModelAuth};
use ovo_ai::models::{CreateModelsOptions, Models, create_models};
use ovo_ai::options::{
    CacheRetention, DeferredFetchOptions, DeferredRequest, DeferredWindow, RequestOptions,
    SimpleStreamOptions, StreamOptions,
};
use ovo_ai::provider::ProviderAuth;
use ovo_ai::stream::{AssistantMessageEvent, AssistantStream};
use ovo_ai::types::content::{AssistantContentBlock, StopReason};
use ovo_ai::types::context::Context;
use ovo_ai::types::deferred::DeferredHandle;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::Model;
use ovo_testkit::faux::{
    FauxDeferredIdSource, FauxDeferredOptions, FauxMessageOptions, FauxModelDefinition,
    FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize, faux_assistant_message,
    faux_assistant_message_with, faux_provider, faux_provider_with_auth, faux_text, faux_thinking,
    faux_tool_call,
};
use ovo_testkit::support::{js_value_eq, vector};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

/// Wall-clock milliseconds for `stampNow` factories.
fn wall_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| {
            i64::try_from(duration.as_millis()).unwrap_or(i64::MAX)
        })
}

fn scripted_assistant(value: &Value) -> AssistantMessage {
    let message: Message = serde_json::from_value(value.clone())
        .unwrap_or_else(|error| panic!("scripted message: {error}"));
    match message {
        Message::Assistant(assistant) => *assistant,
        _ => panic!("scripted message is not an assistant message"),
    }
}

/// Normalize exactly like the vector generator: `durationMs` numbers and
/// wall-clock `timestamp` numbers become zero, recursively.
fn normalized(value: &Value, key: &str, ids: &[(String, String)]) -> Value {
    if key == "durationMs" && value.is_number() {
        return json!(0);
    }
    if key == "timestamp"
        && value
            .as_i64()
            .is_some_and(|number| number >= 1_000_000_000_000)
    {
        return json!(0);
    }
    match value {
        Value::String(text) => {
            let mut replaced = text.clone();
            for (actual, alias) in ids {
                replaced = replaced.replace(actual, &format!("handle:{alias}"));
            }
            Value::String(replaced)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| normalized(item, "", ids)).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(name, child)| (name.clone(), normalized(child, name, ids)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn message_value(message: AssistantMessage) -> Value {
    ovo_ai::json::to_string(&Message::Assistant(Box::new(message)))
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|error| panic!("message json: {error}"))
}

fn recorded_faux_event(event: &AssistantMessageEvent, partial: &AssistantMessage) -> Value {
    let mut value: Value = ovo_ai::json::to_string(event)
        .and_then(|text| ovo_ai::json::from_str(&text))
        .unwrap_or_else(|error| panic!("event json: {error}"));
    if matches!(
        event,
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
    ) {
        return json!({ "type": value["type"], "reason": value["reason"] });
    }
    if let Some(object) = value.as_object_mut() {
        object.insert(String::from("partial"), message_value(partial.clone()));
    }
    value
}

/// parity: AI-FAUX
#[tokio::test]
async fn faux_replays_upstream_stream_vectors() {
    let vectors = vector("vectors/ai/faux.json");
    let ctx = context(vectors["context"].clone());
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    assert!(!cases.is_empty(), "no cases");
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let (_models, faux) = seeded_with(FauxOptions {
            api: Some(String::from("faux")),
            token_size: Some(FauxTokenSize {
                min: Some(2),
                max: Some(2),
            }),
            ..FauxOptions::default()
        });
        if let Some(throws) = case.get("throws").and_then(Value::as_str) {
            let throws = throws.to_owned();
            faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
                move |_context, _options, _state, _model| {
                    let throws = throws.clone();
                    Box::pin(async move { Err(throws) })
                },
            ))]);
        } else if let Some(scripted) = case.get("scripted") {
            let scripted = scripted_assistant(scripted);
            if case.get("stampNow").and_then(Value::as_bool) == Some(true) {
                faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
                    move |_context, _options, _state, _model| {
                        let mut message = scripted.clone();
                        Box::pin(async move {
                            message.timestamp = wall_ms();
                            Ok(message)
                        })
                    },
                ))]);
            } else {
                faux.set_responses(vec![FauxResponseStep::Message(Box::new(scripted))]);
            }
        }
        let mut options = StreamOptions::default();
        if let Some(session_id) = case["options"].get("sessionId").and_then(Value::as_str) {
            options.session_id = Some(session_id.to_owned());
        }
        if case.get("abort").and_then(Value::as_str) == Some("before") {
            let signal = CancellationToken::new();
            signal.cancel();
            options.signal = Some(signal);
        }
        // Upstream's generator drives the faux provider's own `stream` directly
        // (generate-faux.ts `core.stream`), not through the Models layer.
        let mut stream = faux.provider.stream(
            faux.get_model(),
            ovo_ai::transcript::normalize_context(&ctx),
            options,
        );
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(normalized(
                &recorded_faux_event(&event, stream.partial()),
                "",
                &[],
            ));
        }
        let events = Value::Array(events);
        let message = normalized(&message_value(stream.result().await), "", &[]);
        let want_events = normalized(&case["events"], "", &[]);
        let want_message = normalized(&case["message"], "", &[]);
        assert!(
            js_value_eq(&events, &want_events),
            "{name}: events\n  got:  {events}\n  want: {want_events}"
        );
        assert!(
            js_value_eq(&message, &want_message),
            "{name}: message\n  got:  {message}\n  want: {want_message}"
        );
    }
}

fn vector_account_auth() -> ProviderAuth {
    ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Vector account",
            Arc::new(|input| {
                let key = input
                    .credential
                    .and_then(|credential| credential.key.clone());
                let account = input
                    .credential
                    .and_then(|credential| credential.env.as_ref())
                    .and_then(|env| env.get("ACCOUNT_ID"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                Box::pin(async move {
                    let auth = match (key, account) {
                        (Some(key), Some(account)) => {
                            let base_url = format!("https://account.test/{account}");
                            (
                                ModelAuth {
                                    api_key: Some(key),
                                    headers: None,
                                    base_url: Some(base_url),
                                },
                                Some(
                                    json!({"ACCOUNT_ID": account})
                                        .as_object()
                                        .cloned()
                                        .unwrap_or_default(),
                                ),
                            )
                        }
                        (Some(key), None) => (
                            ModelAuth {
                                api_key: Some(key),
                                headers: None,
                                base_url: None,
                            },
                            None,
                        ),
                        (None, _) => (ModelAuth::default(), None),
                    };
                    Ok(Some(AuthResult {
                        auth: auth.0,
                        env: auth.1,
                        source: None,
                    }))
                })
            }),
        )),
        oauth: None,
    }
}

async fn write_vector_account(credentials: &Arc<InMemoryCredentialStore>, account: &str) {
    let account = account.to_owned();
    credentials
        .modify(
            "faux",
            Box::new(move |_| {
                let key = format!("{account}-key");
                let env = json!({"ACCOUNT_ID": account})
                    .as_object()
                    .cloned()
                    .unwrap_or_default();
                Box::pin(async move {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(key.into()),
                        env: Some(env),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("write vector account: {error}"));
}

fn deferred_vector_faux(case: &Value) -> FauxProvider {
    let deferred = case.get("deferred").map(|options| FauxDeferredOptions {
        pending_fetches: options
            .get("pendingFetches")
            .and_then(Value::as_u64)
            .map_or(0, |count| {
                usize::try_from(count).unwrap_or_else(|_| panic!("pendingFetches too large"))
            }),
        poll_after_ms: options.get("pollAfterMs").and_then(Value::as_u64),
    });
    let models = case
        .get("models")
        .and_then(Value::as_array)
        .map_or_default(|definitions| {
            definitions
                .iter()
                .map(|definition| FauxModelDefinition {
                    id: definition["id"]
                        .as_str()
                        .unwrap_or_else(|| panic!("model id required"))
                        .to_owned(),
                    name: definition
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    reasoning: false,
                    context_window: 128_000,
                    max_tokens: 16_384,
                    input: None,
                    rank: None,
                    label: None,
                })
                .collect()
        });
    faux_provider_with_auth(
        FauxOptions {
            api: Some(String::from("faux")),
            models,
            deferred,
            token_size: Some(FauxTokenSize {
                min: Some(2),
                max: Some(2),
            }),
            ..FauxOptions::default()
        },
        vector_account_auth(),
    )
    .unwrap_or_else(|error| panic!("deferred vector faux: {error}"))
}

fn deferred_request(value: &Value) -> Result<DeferredRequest, &'static str> {
    match value {
        Value::Bool(enabled) => Ok(DeferredRequest::Enabled(*enabled)),
        Value::Object(options) => Ok(DeferredRequest::Options {
            window: match options.get("window") {
                None => None,
                Some(window) => Some(match window.as_str() {
                    Some("15m") => DeferredWindow::Minutes15,
                    Some("1h") => DeferredWindow::Hour1,
                    Some("24h") => DeferredWindow::Hours24,
                    _ => return Err("invalid deferred window"),
                }),
            },
        }),
        _ => Err("expected deferred boolean or object"),
    }
}

fn vector_model<'a>(faux: &'a FauxProvider, operation: &Value) -> &'a Model {
    match operation.get("model").and_then(Value::as_str) {
        Some(id) => faux
            .model_by_id(id)
            .unwrap_or_else(|| panic!("vector model {id}")),
        None => faux.get_model(),
    }
}

fn vector_handle(
    request: &Value,
    handles: &std::collections::HashMap<String, DeferredHandle>,
    model: &Model,
) -> DeferredHandle {
    let reference = if let Some(reference) = request.as_str() {
        reference
    } else {
        request["ref"]
            .as_str()
            .unwrap_or_else(|| panic!("handle ref"))
    };
    let mut handle = handles.get(reference).cloned().unwrap_or_else(|| {
        DeferredHandle::new(
            model.provider.as_str(),
            model.id.clone(),
            model.api.as_str(),
            reference,
        )
    });
    if let Some(set) = request.get("set").and_then(Value::as_object) {
        if let Some(provider) = set.get("provider").and_then(Value::as_str) {
            provider.clone_into(&mut handle.provider);
        }
        if let Some(model_id) = set.get("modelId").and_then(Value::as_str) {
            model_id.clone_into(&mut handle.model_id);
        }
        if let Some(api) = set.get("api").and_then(Value::as_str) {
            api.clone_into(&mut handle.api);
        }
        if let Some(id) = set.get("id").and_then(Value::as_str) {
            id.clone_into(&mut handle.id);
        }
    }
    handle
}

fn response_recorder(responses: &Arc<Mutex<Vec<Value>>>) -> ovo_ai::options::OnResponse {
    let responses = Arc::clone(responses);
    Arc::new(move |metadata, model| {
        let responses = Arc::clone(&responses);
        let record = json!({
            "status": metadata.status,
            "model": model.id,
            "baseUrl": model.base_url,
        });
        Box::pin(async move {
            responses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(record);
        })
    })
}

async fn drain_deferred_stream(mut stream: AssistantStream) -> (Vec<Value>, AssistantMessage) {
    let mut terminals = Vec::new();
    while let Some(event) = stream.next().await {
        if matches!(
            event,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        ) {
            terminals.push(recorded_faux_event(&event, stream.partial()));
        }
    }
    (terminals, stream.result().await)
}

/// One deferred vector case's replay state: the credential store, registry,
/// current faux incarnation, handle aliases and recorded operation outputs.
struct DeferredVectorReplay {
    credentials: Arc<InMemoryCredentialStore>,
    models: Arc<Models>,
    faux: FauxProvider,
    ctx: Context,
    handles: std::collections::HashMap<String, DeferredHandle>,
    handle_ids: Vec<(String, String)>,
    operations: Vec<Value>,
    factories: Vec<Arc<AtomicUsize>>,
}

impl DeferredVectorReplay {
    async fn new(case: &Value, ctx: Context) -> Self {
        let credentials = Arc::new(InMemoryCredentialStore::new());
        write_vector_account(&credentials, "default").await;
        let store: Arc<dyn CredentialStore> = Arc::<InMemoryCredentialStore>::clone(&credentials);
        let mut create = CreateModelsOptions::default();
        create.credentials = Some(store);
        let models = create_models(create);
        let faux = deferred_vector_faux(case);
        models.set_provider(Arc::clone(&faux.provider));
        Self {
            credentials,
            models,
            faux,
            ctx,
            handles: std::collections::HashMap::new(),
            handle_ids: Vec::new(),
            operations: Vec::new(),
            factories: Vec::new(),
        }
    }

    fn observe(&mut self, operation: &Value, extra: Vec<(&str, Value)>) {
        let mut output = operation
            .as_object()
            .cloned()
            .unwrap_or_else(|| panic!("operation object"));
        for (key, value) in extra {
            output.insert(key.to_owned(), value);
        }
        let state = self
            .faux
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let calls: Vec<_> = self
            .factories
            .iter()
            .map(|count| count.load(Ordering::SeqCst))
            .collect();
        output.insert(
            String::from("state"),
            json!({
                "callCount": state.call_count,
                "deferredFetchCount": state.deferred_fetch_count,
                "cancelledDeferred": state.cancelled_deferred,
                "factoryCalls": calls,
            }),
        );
        self.operations
            .push(normalized(&Value::Object(output), "", &self.handle_ids));
    }

    fn queue(&mut self, operation: &Value) {
        let count = Arc::new(AtomicUsize::new(0));
        self.factories.push(Arc::clone(&count));
        let response = match (operation["text"].as_str(), operation["throws"].as_str()) {
            (Some(text), None) => Ok(text.to_owned()),
            (None, Some(error)) => Err(error.to_owned()),
            _ => panic!("expected one queued text or factory error"),
        };
        let count_factory = operation.get("countFactory").is_some_and(|value| {
            value
                .as_bool()
                .unwrap_or_else(|| panic!("expected boolean countFactory"))
        });
        self.faux
            .append_responses(vec![FauxResponseStep::Factory(Box::new(
                move |_, _, _, _| {
                    let calls = count.fetch_add(1, Ordering::SeqCst) + 1;
                    let response = response.clone();
                    Box::pin(async move {
                        let mut text = response?;
                        if count_factory {
                            text = format!("{text}-{calls}");
                        }
                        Ok(faux_assistant_message_with(
                            vec![faux_text(&text)],
                            &FauxMessageOptions {
                                timestamp: Some(1234),
                                ..FauxMessageOptions::default()
                            },
                        ))
                    })
                },
            ))]);
        self.observe(operation, Vec::new());
    }

    async fn account(&mut self, operation: &Value) {
        write_vector_account(
            &self.credentials,
            operation["account"]
                .as_str()
                .unwrap_or_else(|| panic!("account")),
        )
        .await;
        self.observe(operation, Vec::new());
    }

    fn restart(&mut self, case: &Value, operation: &Value) {
        self.faux = deferred_vector_faux(case);
        self.models.set_provider(Arc::clone(&self.faux.provider));
        self.observe(operation, Vec::new());
    }

    async fn submit(&mut self, operation: &Value) -> Result<(), &'static str> {
        let model = vector_model(&self.faux, operation).clone();
        let mut options = SimpleStreamOptions::default();
        options.deferred = Some(deferred_request(&operation["deferred"])?);
        options.base.signal = aborted_signal(operation);
        let stream = self.models.stream_simple(&model, &self.ctx, Some(options));
        let (terminals, message) = drain_deferred_stream(stream).await;
        if let Some(handle) = message.deferred.clone() {
            let alias = operation["as"]
                .as_str()
                .unwrap_or_else(|| panic!("submit alias"))
                .to_owned();
            if !self
                .handle_ids
                .iter()
                .any(|(actual, _)| actual == &handle.id)
            {
                self.handle_ids.push((handle.id.clone(), alias.clone()));
            }
            self.handles.insert(alias, handle);
        }
        self.observe(
            operation,
            vec![
                ("terminals", Value::Array(terminals)),
                ("message", message_value(message)),
            ],
        );
        Ok(())
    }

    async fn fetch(&mut self, operation: &Value) {
        let model = vector_model(&self.faux, operation).clone();
        let handle = vector_handle(&operation["handle"], &self.handles, &model);
        let mut options = DeferredFetchOptions {
            wait: operation.get("wait").and_then(Value::as_u64),
            ..DeferredFetchOptions::default()
        };
        options.base.signal = aborted_signal(operation);
        let responses = Arc::new(Mutex::new(Vec::new()));
        if vector_flag(operation, "onResponse") {
            options.base.on_response = Some(response_recorder(&responses));
        }
        let stream = self.models.stream_deferred(&model, &handle, Some(options));
        let (terminals, message) = drain_deferred_stream(stream).await;
        let mut extra = vec![
            ("terminals", Value::Array(terminals)),
            ("message", message_value(message)),
        ];
        if vector_flag(operation, "onResponse") {
            extra.push(("onResponse", recorded_responses(&responses)));
        }
        self.observe(operation, extra);
    }

    async fn cancel(&mut self, operation: &Value) {
        let model = vector_model(&self.faux, operation).clone();
        let handle = vector_handle(&operation["handle"], &self.handles, &model);
        let responses = Arc::new(Mutex::new(Vec::new()));
        let times = operation.get("times").and_then(Value::as_u64).unwrap_or(1);
        let mut results = Vec::new();
        for _ in 0..times {
            let mut options = RequestOptions::default();
            if vector_flag(operation, "onResponse") {
                options.on_response = Some(response_recorder(&responses));
            }
            match self
                .models
                .cancel_deferred(&model, &handle, Some(options))
                .await
            {
                Ok(()) => results.push(json!({"ok": true})),
                Err(error) => results.push(json!({
                    "error": {
                        "code": error.code.as_str(),
                        "message": error.to_string(),
                    }
                })),
            }
        }
        let mut extra = vec![("results", Value::Array(results))];
        if vector_flag(operation, "onResponse") {
            extra.push(("onResponse", recorded_responses(&responses)));
        }
        self.observe(operation, extra);
    }

    async fn run(mut self, case: &Value) -> Vec<Value> {
        for operation in case["operations"].as_array().cloned().unwrap_or_default() {
            match operation["op"].as_str().unwrap_or_else(|| panic!("op")) {
                "queue" => self.queue(&operation),
                "account" => self.account(&operation).await,
                "restart" => self.restart(case, &operation),
                "submit" => self
                    .submit(&operation)
                    .await
                    .unwrap_or_else(|error| panic!("{error}")),
                "fetch" => self.fetch(&operation).await,
                "cancel" => self.cancel(&operation).await,
                other => panic!("unknown deferred vector op {other}"),
            }
        }
        self.operations
    }
}

fn vector_flag(operation: &Value, name: &str) -> bool {
    match operation.get(name) {
        Some(Value::Bool(enabled)) => *enabled,
        Some(Value::Array(_)) => true,
        _ => false,
    }
}

fn aborted_signal(operation: &Value) -> Option<CancellationToken> {
    if !vector_flag(operation, "abort") {
        return None;
    }
    let signal = CancellationToken::new();
    signal.cancel();
    Some(signal)
}

fn recorded_responses(responses: &Arc<Mutex<Vec<Value>>>) -> Value {
    Value::Array(
        responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
    )
}

/// parity: AI-DEFERRED
#[tokio::test]
async fn faux_replays_upstream_deferred_vectors() {
    let vectors = vector("vectors/ai/deferred.json");
    let ctx = context(vectors["context"].clone());
    for case in vectors["cases"].as_array().expect("validated cases") {
        let name = case["name"].as_str().unwrap_or("?");
        let replay = DeferredVectorReplay::new(case, ctx.clone()).await;
        let got = Value::Array(replay.run(case).await);
        let want = case["operations"].clone();
        assert!(
            js_value_eq(&got, &want),
            "{name}: operations\n  got:  {got}\n  want: {want}"
        );
    }
}

#[tokio::test]
async fn deferred_replay_requires_valid_submission() {
    let vectors = vector("vectors/ai/deferred.json");
    let case = vectors["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "submission-request-shapes")
        .unwrap();
    let mut replay = DeferredVectorReplay::new(case, context(vectors["context"].clone())).await;
    let mut submit = case["operations"][1].clone();
    assert_eq!(submit["op"], "submit");
    submit.as_object_mut().unwrap().shift_remove("deferred");
    replay.queue(&case["operations"][0]);
    assert!(replay.submit(&submit).await.is_err());
    for invalid in [
        Value::Null,
        json!("false"),
        json!(0),
        json!([]),
        json!({"window":null}),
        json!({"window":24}),
        json!({"window":"25h"}),
    ] {
        submit["deferred"] = invalid;
        assert!(replay.submit(&submit).await.is_err(), "{submit}");
    }
    assert_eq!(replay.faux.state.lock().unwrap().call_count, 0);
    assert_eq!(replay.faux.pending_count(), 1);
    for request in [
        json!(false),
        json!(true),
        json!({}),
        json!({"window":"15m"}),
        json!({"window":"1h"}),
        json!({"window":"24h"}),
    ] {
        if request != false {
            replay.queue(&case["operations"][0]);
        }
        submit["deferred"] = request;
        replay.submit(&submit).await.expect("valid request");
        assert_eq!(
            replay.handles.remove("plain").is_some(),
            submit["deferred"] != false
        );
    }
    assert_eq!(replay.faux.state.lock().unwrap().call_count, 6);
}

fn seeded() -> (Arc<Models>, FauxProvider) {
    seeded_with(FauxOptions::default())
}

fn seeded_with(options: FauxOptions) -> (Arc<Models>, FauxProvider) {
    let models = create_models(CreateModelsOptions::default());
    let faux = faux_provider(options).unwrap_or_else(|e| panic!("faux provider: {e}"));
    models.set_provider(Arc::clone(&faux.provider));
    (models, faux)
}

fn context(value: Value) -> Context {
    serde_json::from_value(value).unwrap_or_else(|error| panic!("context: {error}"))
}

fn user_context(text: &str) -> Context {
    context(json!({
        "messages": [{"role": "user", "content": text, "timestamp": 0}],
    }))
}

fn message_step(content: Vec<AssistantContentBlock>) -> FauxResponseStep {
    FauxResponseStep::Message(Box::new(faux_assistant_message(content)))
}

async fn collect_events(mut stream: AssistantStream) -> Vec<AssistantMessageEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}

const fn event_type(event: &AssistantMessageEvent) -> &'static str {
    match event {
        AssistantMessageEvent::Start => "start",
        AssistantMessageEvent::TextStart { .. } => "text_start",
        AssistantMessageEvent::TextDelta { .. } => "text_delta",
        AssistantMessageEvent::TextEnd { .. } => "text_end",
        AssistantMessageEvent::ThinkingStart { .. } => "thinking_start",
        AssistantMessageEvent::ThinkingDelta { .. } => "thinking_delta",
        AssistantMessageEvent::ThinkingEnd { .. } => "thinking_end",
        AssistantMessageEvent::ToolcallStart { .. } => "toolcall_start",
        AssistantMessageEvent::ToolcallDelta { .. } => "toolcall_delta",
        AssistantMessageEvent::ToolcallEnd { .. } => "toolcall_end",
        AssistantMessageEvent::Done { .. } => "done",
        AssistantMessageEvent::Error { .. } => "error",
        _ => "unknown",
    }
}

fn call_count(faux: &FauxProvider) -> usize {
    faux.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .call_count
}

fn args(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        other => panic!("arguments must be an object: {other}"),
    }
}

fn text_of(message: &AssistantMessage) -> &str {
    message
        .content
        .iter()
        .find_map(|block| match block {
            AssistantContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("a text block"))
}

#[tokio::test]
async fn registers_a_custom_provider_and_estimates_usage() {
    let (models, faux) = seeded();
    faux.set_responses(vec![message_step(vec![faux_text("hello world")])]);
    let ctx = context(json!({
        "systemPrompt": "Be concise.",
        "messages": [{"role": "user", "content": "hi there", "timestamp": 0}],
    }));
    let response = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(
        response.content,
        vec![faux_text("hello world")],
        "{response:?}"
    );
    assert!(response.usage.input > 0, "{:?}", response.usage);
    assert!(response.usage.output > 0, "{:?}", response.usage);
    assert_eq!(
        response.usage.total_tokens,
        response.usage.input + response.usage.output
    );
    assert_eq!(call_count(&faux), 1);
}

#[tokio::test]
async fn supports_helper_blocks_for_text_thinking_and_tool_calls() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![
                faux_thinking("think"),
                faux_tool_call("echo", args(json!({"text": "hi"})), None),
                faux_text("done"),
            ],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let response = models
        .complete(faux.get_model(), &user_context("hi"), None)
        .await;
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(response.content.len(), 3, "{:?}", response.content);
    let [thinking, call, text] = &response.content[..] else {
        panic!("three blocks: {:?}", response.content);
    };
    assert_eq!(thinking, &faux_thinking("think"), "thinking block");
    match call {
        AssistantContentBlock::ToolCall(call) => {
            assert!(!call.id.is_empty(), "tool call id");
            assert_eq!(call.name, "echo");
            assert_eq!(call.arguments, args(json!({"text": "hi"})));
        }
        other => panic!("tool call block: {other:?}"),
    }
    assert_eq!(text, &faux_text("done"), "text block");
}

#[tokio::test]
async fn supports_multiple_models_with_per_model_reasoning_and_model_aware_factories() {
    let (models, faux) = seeded_with(FauxOptions {
        models: vec![
            FauxModelDefinition {
                id: String::from("faux-fast"),
                name: Some(String::from("Faux Fast")),
                reasoning: false,
                context_window: 128_000,
                max_tokens: 16_384,
                input: None,
                rank: Some(7.0),
                label: Some(String::from("fast lane")),
            },
            FauxModelDefinition {
                id: String::from("faux-thinker"),
                name: Some(String::from("Faux Thinker")),
                reasoning: true,
                context_window: 128_000,
                max_tokens: 16_384,
                input: None,
                rank: None,
                label: None,
            },
        ],
        ..FauxOptions::default()
    });
    let factory = || {
        FauxResponseStep::Factory(Box::new(|_context, _options, _state, model| {
            let text = format!("{}:{}", model.id, model.reasoning);
            Box::pin(async move { Ok(faux_assistant_message(vec![faux_text(&text)])) })
        }))
    };
    faux.set_responses(vec![factory(), factory()]);
    assert_eq!(faux.models()[0].rank, Some(7.0));
    assert_eq!(faux.models()[0].label.as_deref(), Some("fast lane"));
    assert_eq!(
        faux.models()
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        ["faux-fast", "faux-thinker"]
    );
    assert_eq!(faux.get_model().id, faux.models()[0].id);
    assert!(
        !faux
            .model_by_id("faux-fast")
            .unwrap_or_else(|| panic!("faux-fast model"))
            .reasoning
    );
    assert!(
        faux.model_by_id("faux-thinker")
            .unwrap_or_else(|| panic!("faux-thinker model"))
            .reasoning
    );
    let fast = models
        .complete(
            faux.model_by_id("faux-fast")
                .unwrap_or_else(|| panic!("faux-fast model")),
            &user_context("hi"),
            None,
        )
        .await;
    let thinker = models
        .complete(
            faux.model_by_id("faux-thinker")
                .unwrap_or_else(|| panic!("faux-thinker model")),
            &user_context("hi"),
            None,
        )
        .await;
    assert_eq!(text_of(&fast), "faux-fast:false");
    assert_eq!(text_of(&thinker), "faux-thinker:true");
}

#[tokio::test]
async fn rewrites_api_provider_and_model_on_returned_messages() {
    let (models, faux) = seeded_with(FauxOptions {
        api: Some(String::from("faux:test")),
        provider: Some(String::from("faux-provider")),
        models: vec![FauxModelDefinition {
            id: String::from("faux-model"),
            name: None,
            reasoning: false,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        ..FauxOptions::default()
    });
    faux.set_responses(vec![message_step(vec![faux_text("hello")])]);
    let response = models
        .complete(faux.get_model(), &user_context("hi"), None)
        .await;
    assert_eq!(response.api.as_str(), "faux:test");
    assert_eq!(response.provider.as_str(), "faux-provider");
    assert_eq!(response.model, "faux-model");
}

#[tokio::test]
async fn consumes_queued_responses_in_order_and_errors_when_exhausted() {
    let (models, faux) = seeded();
    faux.set_responses(vec![
        message_step(vec![faux_text("first")]),
        message_step(vec![faux_text("second")]),
    ]);
    let ctx = user_context("hi");
    let first = models.complete(faux.get_model(), &ctx, None).await;
    let second = models.complete(faux.get_model(), &ctx, None).await;
    let exhausted = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(text_of(&first), "first");
    assert_eq!(text_of(&second), "second");
    assert_eq!(exhausted.stop_reason, StopReason::Error);
    assert_eq!(
        exhausted.error_message.as_deref(),
        Some("No more faux responses queued")
    );
    assert_eq!(faux.pending_count(), 0);
    assert_eq!(call_count(&faux), 3);
}

#[tokio::test]
async fn can_replace_and_append_queued_responses() {
    let (models, faux) = seeded();
    faux.set_responses(vec![message_step(vec![faux_text("first")])]);
    let ctx = user_context("hi");
    let first = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(text_of(&first), "first");
    assert_eq!(faux.pending_count(), 0);
    faux.set_responses(vec![message_step(vec![faux_text("second")])]);
    assert_eq!(faux.pending_count(), 1);
    let second = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(text_of(&second), "second");
    faux.append_responses(vec![
        message_step(vec![faux_text("third")]),
        message_step(vec![faux_text("fourth")]),
    ]);
    assert_eq!(faux.pending_count(), 2);
    let third = models.complete(faux.get_model(), &ctx, None).await;
    let fourth = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(text_of(&third), "third");
    assert_eq!(text_of(&fourth), "fourth");
    assert_eq!(faux.pending_count(), 0);
}

#[tokio::test]
async fn supports_async_response_factories() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        |context, _options, state, _model| {
            let text = format!("{}:{}", context.messages().len(), state.call_count);
            Box::pin(async move { Ok(faux_assistant_message(vec![faux_text(&text)])) })
        },
    ))]);
    let response = models
        .complete(faux.get_model(), &user_context("hi"), None)
        .await;
    assert_eq!(text_of(&response), "1:1");
}

#[tokio::test]
async fn emits_an_error_when_a_response_factory_throws() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        |_context, _options, _state, _model| Box::pin(async move { Err(String::from("boom")) }),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(event_type(&events[0]), "error");
    let AssistantMessageEvent::Error {
        reason,
        error_message,
    } = &events[0]
    else {
        panic!("error event: {events:?}");
    };
    assert_eq!(reason, &ovo_ai::stream::ErrorReason::Error);
    assert_eq!(error_message, "boom");
}

#[tokio::test]
async fn rejects_a_queued_response_without_a_terminal_stop_reason() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("partial")],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::Pending),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    assert!(
        events.iter().all(|event| event_type(event) != "done"),
        "{events:?}"
    );
    let terminal = events.last().unwrap_or_else(|| panic!("a terminal event"));
    assert_eq!(event_type(terminal), "error");
    let AssistantMessageEvent::Error {
        reason,
        error_message,
    } = terminal
    else {
        panic!("error event: {terminal:?}");
    };
    assert_eq!(reason, &ovo_ai::stream::ErrorReason::Error);
    assert_eq!(error_message, "Faux response ended without a stop reason");
}

#[tokio::test]
async fn estimates_prompt_and_output_tokens_from_serialized_context() {
    let (models, faux) = seeded();
    faux.set_responses(vec![message_step(vec![faux_text("done")])]);
    let tool = json!({
        "name": "echo",
        "description": "Echo back text",
        "parameters": {"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}},
    });
    let prior = serde_json::to_value(Message::Assistant(Box::new(faux_assistant_message(vec![
        faux_text("prior"),
    ]))))
    .unwrap_or_else(|error| panic!("assistant message serializes: {error}"));
    let ctx = context(json!({
        "systemPrompt": "sys",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "mimeType": "image/png", "data": "abcd"},
                ],
                "timestamp": 1,
            },
            prior,
            {
                "role": "toolResult",
                "toolCallId": "tool-1",
                "toolName": "echo",
                "content": [{"type": "text", "text": "tool out"}],
                "isError": false,
                "timestamp": 2,
            },
        ],
        "tools": [tool.clone()],
    }));
    let response = models.complete(faux.get_model(), &ctx, None).await;
    let tools_json = ovo_ai::json::to_string(&json!([tool]))
        .unwrap_or_else(|error| panic!("tools serialize: {error}"));
    let prompt_text = [
        "system:sys",
        "user:hello\n[image:image/png:4]",
        "assistant:prior",
        "toolResult:echo\ntool out",
        &format!("tools:{tools_json}"),
    ]
    .join("\n\n");
    let expected_prompt_tokens = ovo_ai::text::js_len(&prompt_text).div_ceil(4) as u64;
    let expected_output_tokens = "done".len().div_ceil(4) as u64;
    assert_eq!(response.usage.input, expected_prompt_tokens, "{response:?}");
    assert_eq!(response.usage.output, expected_output_tokens);
    assert_eq!(response.usage.cache_read, 0);
    assert_eq!(response.usage.cache_write, 0);
    assert_eq!(
        response.usage.total_tokens,
        expected_prompt_tokens + expected_output_tokens
    );
}

#[tokio::test]
async fn does_not_share_cache_across_sessions_or_requests_without_session_id() {
    let (models, faux) = seeded();
    faux.set_responses(vec![
        message_step(vec![faux_text("first")]),
        message_step(vec![faux_text("second")]),
        message_step(vec![faux_text("third")]),
    ]);
    let short = |session: &str| {
        let mut value = StreamOptions::default();
        value.session_id = Some(String::from(session));
        value.cache_retention = Some(CacheRetention::Short);
        value
    };
    let mut messages = vec![json!({"role": "user", "content": "hello", "timestamp": 0})];
    let first = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": messages.clone()})),
            Some(short("session-1")),
        )
        .await;
    assert!(first.usage.cache_write > 0, "{:?}", first.usage);
    messages.push(
        serde_json::to_value(Message::Assistant(Box::new(first.clone())))
            .unwrap_or_else(|error| panic!("serialize: {error}")),
    );
    messages.push(json!({"role": "user", "content": "follow up", "timestamp": 1}));
    let ctx = context(json!({"messages": messages}));
    let second = models
        .complete(faux.get_model(), &ctx, Some(short("session-2")))
        .await;
    assert_eq!(second.usage.cache_read, 0, "{:?}", second.usage);
    assert!(second.usage.cache_write > 0, "{:?}", second.usage);
    let third = models.complete(faux.get_model(), &ctx, None).await;
    assert_eq!(third.usage.cache_read, 0, "{:?}", third.usage);
    assert_eq!(third.usage.cache_write, 0, "{:?}", third.usage);
}

#[tokio::test]
async fn simulates_prompt_caching_per_session_id() {
    let (models, faux) = seeded();
    faux.set_responses(vec![
        message_step(vec![faux_text("first")]),
        message_step(vec![faux_text("second")]),
    ]);
    let options = |()| {
        let mut value = StreamOptions::default();
        value.session_id = Some(String::from("session-1"));
        value.cache_retention = Some(CacheRetention::Short);
        value
    };
    let mut messages = vec![json!({"role": "user", "content": "hello", "timestamp": 0})];
    let first = models
        .complete(
            faux.get_model(),
            &context(json!({"systemPrompt": "Be concise.", "messages": messages.clone()})),
            Some(options(())),
        )
        .await;
    assert_eq!(first.usage.cache_read, 0, "{:?}", first.usage);
    assert!(first.usage.cache_write > 0, "{:?}", first.usage);
    messages.push(
        serde_json::to_value(Message::Assistant(Box::new(first.clone())))
            .unwrap_or_else(|error| panic!("serialize: {error}")),
    );
    messages.push(json!({"role": "user", "content": "follow up", "timestamp": 1}));
    let second = models
        .complete(
            faux.get_model(),
            &context(json!({"systemPrompt": "Be concise.", "messages": messages})),
            Some(options(())),
        )
        .await;
    assert!(second.usage.cache_read > 0, "{:?}", second.usage);
    assert!(
        second.usage.input + second.usage.cache_read > second.usage.input,
        "{:?}",
        second.usage
    );
}

#[tokio::test]
async fn counts_cached_characters_up_to_the_first_difference_in_the_joined_prompt() {
    let (models, faux) = seeded();
    faux.set_responses(vec![
        message_step(vec![faux_text("a")]),
        message_step(vec![faux_text("b")]),
        message_step(vec![faux_text("c")]),
    ]);
    let options = |()| {
        let mut value = StreamOptions::default();
        value.session_id = Some(String::from("session-1"));
        value.cache_retention = Some(CacheRetention::Short);
        value
    };
    let user = |content: &str| json!({"role": "user", "content": content, "timestamp": 1});
    // Prompt texts: "user:hello world" (16 characters), then 16 + 2 +
    // "user:next" (9) = 27.
    let first = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": [user("hello world")]})),
            Some(options(())),
        )
        .await;
    assert_eq!(first.usage.input, 0, "{:?}", first.usage);
    assert_eq!(first.usage.cache_read, 0, "{:?}", first.usage);
    assert_eq!(first.usage.cache_write, 4, "{:?}", first.usage);
    let extended = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": [user("hello world"), user("next")]})),
            Some(options(())),
        )
        .await;
    assert_eq!(extended.usage.input, 0, "{:?}", extended.usage);
    assert_eq!(extended.usage.cache_read, 4, "{:?}", extended.usage);
    assert_eq!(extended.usage.cache_write, 3, "{:?}", extended.usage);
    // The first message now differs after "user:hello w" (12
    // characters): "user:hello wide" + 2 + 9 = 26.
    let edited = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": [user("hello wide"), user("next")]})),
            Some(options(())),
        )
        .await;
    assert_eq!(edited.usage.input, 0, "{:?}", edited.usage);
    assert_eq!(edited.usage.cache_read, 3, "{:?}", edited.usage);
    assert_eq!(edited.usage.cache_write, 4, "{:?}", edited.usage);
}

#[tokio::test]
async fn does_not_simulate_caching_when_cache_retention_is_none() {
    let (models, faux) = seeded();
    faux.set_responses(vec![
        message_step(vec![faux_text("first")]),
        message_step(vec![faux_text("second")]),
    ]);
    let options = |()| {
        let mut value = StreamOptions::default();
        value.session_id = Some(String::from("session-1"));
        value.cache_retention = Some(CacheRetention::None);
        value
    };
    let mut messages = vec![json!({"role": "user", "content": "hello", "timestamp": 0})];
    let _ = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": messages.clone()})),
            Some(options(())),
        )
        .await;
    messages.push(
        serde_json::to_value(Message::Assistant(Box::new(faux_assistant_message(vec![
            faux_text("first"),
        ]))))
        .unwrap_or_else(|error| panic!("serialize: {error}")),
    );
    messages.push(json!({"role": "user", "content": "follow up", "timestamp": 1}));
    let second = models
        .complete(
            faux.get_model(),
            &context(json!({"messages": messages})),
            Some(options(())),
        )
        .await;
    assert_eq!(second.usage.cache_read, 0, "{:?}", second.usage);
    assert_eq!(second.usage.cache_write, 0, "{:?}", second.usage);
}

#[tokio::test]
async fn streams_thinking_text_and_partial_tool_call_deltas() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![
                faux_thinking("thinking text"),
                faux_text("answer text"),
                faux_tool_call(
                    "echo",
                    args(json!({"text": "hi", "count": 12})),
                    Some("tool-1"),
                ),
            ],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    let types: Vec<&'static str> = events.iter().map(event_type).collect();
    for expected in [
        "thinking_start",
        "thinking_delta",
        "text_start",
        "text_delta",
        "toolcall_start",
        "toolcall_delta",
        "toolcall_end",
    ] {
        assert!(types.contains(&expected), "{expected} in {types:?}");
    }
    let deltas: String = events
        .iter()
        .filter_map(|event| match event {
            AssistantMessageEvent::ToolcallDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        events
            .iter()
            .filter(|event| matches!(event, AssistantMessageEvent::ToolcallDelta { .. }))
            .count()
            > 1,
        "{events:?}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&deltas)
            .unwrap_or_else(|error| panic!("arguments parse: {error}")),
        json!({"text": "hi", "count": 12})
    );
}

#[tokio::test]
async fn streams_an_exact_event_order_for_fixed_size_chunks() {
    let (models, faux) = seeded_with(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![
                faux_thinking("go"),
                faux_text("ok"),
                faux_tool_call("echo", Map::new(), Some("tool-1")),
            ],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let mut types = Vec::new();
    while let Some(event) = stream.next().await {
        if types.is_empty() {
            assert_eq!(event_type(&event), "start");
            assert_eq!(stream.partial().stop_reason, StopReason::Pending);
        }
        types.push(event_type(&event));
    }
    assert_eq!(
        types,
        [
            "start",
            "thinking_start",
            "thinking_delta",
            "thinking_end",
            "text_start",
            "text_delta",
            "text_end",
            "toolcall_start",
            "toolcall_delta",
            "toolcall_end",
            "done",
        ]
    );
}

#[derive(Clone, Copy)]
enum DeltaKind {
    Thinking,
    Text,
    ToolCall,
}

fn delta_strings(events: &[AssistantMessageEvent], kind: DeltaKind) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| match (kind, event) {
            (DeltaKind::Thinking, AssistantMessageEvent::ThinkingDelta { delta, .. })
            | (DeltaKind::Text, AssistantMessageEvent::TextDelta { delta, .. })
            | (DeltaKind::ToolCall, AssistantMessageEvent::ToolcallDelta { delta, .. }) => {
                Some(delta.as_str())
            }
            _ => None,
        })
        .collect()
}

fn reference_utf16_chunks(text: &str, char_size: usize) -> Vec<String> {
    let len = ovo_ai::text::js_len(text);
    if len == 0 {
        return vec![String::new()];
    }
    (0..len)
        .step_by(char_size)
        .map(|start| ovo_ai::text::js_slice(text, start, start + char_size).to_owned())
        .collect()
}

#[tokio::test]
async fn fixed_chunk_boundaries_match_utf16() {
    let (models, faux) = seeded_with(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    });
    let long = "abcd".repeat(1000);
    faux.set_responses(vec![
        message_step(vec![
            faux_thinking("abc😀def"),
            faux_text("abc😀def"),
            faux_tool_call("echo", args(json!({"ab": "😀x"})), Some("tool-1")),
        ]),
        message_step(vec![faux_thinking(""), faux_text("")]),
        message_step(vec![faux_text(&long)]),
    ]);

    let first = collect_events(models.stream(faux.get_model(), &user_context("hi"), None)).await;
    assert_eq!(
        delta_strings(&first, DeltaKind::Thinking),
        ["abc", "def"],
        "thinking split surrogate"
    );
    assert_eq!(
        delta_strings(&first, DeltaKind::Text),
        ["abc", "def"],
        "text split surrogate"
    );
    assert_eq!(
        delta_strings(&first, DeltaKind::ToolCall),
        ["{\"ab", "\":\"", "x\"}"],
        "tool-call serialized arguments split surrogate"
    );

    let empty = collect_events(models.stream(faux.get_model(), &user_context("hi"), None)).await;
    assert_eq!(
        delta_strings(&empty, DeltaKind::Thinking),
        [""],
        "empty thinking emits one empty chunk"
    );
    assert_eq!(
        delta_strings(&empty, DeltaKind::Text),
        [""],
        "empty text emits one empty chunk"
    );

    let large = collect_events(models.stream(faux.get_model(), &user_context("hi"), None)).await;
    let large_chunks = delta_strings(&large, DeltaKind::Text);
    assert_eq!(
        large_chunks.len(),
        1000,
        "4,000 ASCII chars -> 1,000 chunks"
    );
    assert!(
        large_chunks.iter().all(|chunk| *chunk == "abcd"),
        "every 4-char chunk matches"
    );

    let samples = [
        "",
        "😀",
        "😀abcdef",
        "a😀bcdef",
        "ab😀cdef",
        "abc😀def",
        "abc😀",
        "😀😀😀",
        "ééééé",
        "0123456😀789",
    ];
    for token_size in [1u32, 2u32] {
        let (sized_models, sized_faux) = seeded_with(FauxOptions {
            token_size: Some(FauxTokenSize {
                min: Some(token_size),
                max: Some(token_size),
            }),
            ..FauxOptions::default()
        });
        sized_faux.set_responses(
            samples
                .iter()
                .map(|sample| message_step(vec![faux_text(sample)]))
                .collect(),
        );
        for sample in samples {
            let events = collect_events(sized_models.stream(
                sized_faux.get_model(),
                &user_context("hi"),
                None,
            ))
            .await;
            let got = delta_strings(&events, DeltaKind::Text);
            let want = reference_utf16_chunks(sample, usize::try_from(token_size * 4).unwrap_or(4));
            assert_eq!(got, want, "token_size={token_size} sample={sample:?}");
        }
    }
}

#[tokio::test]
async fn streams_multiple_tool_calls_in_one_message() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![
                faux_tool_call("echo", args(json!({"text": "one"})), Some("tool-1")),
                faux_tool_call("echo", args(json!({"text": "two"})), Some("tool-2")),
            ],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    let count = |kind: &str| {
        events
            .iter()
            .filter(|event| event_type(event) == kind)
            .count()
    };
    assert_eq!(count("toolcall_start"), 2, "{events:?}");
    assert_eq!(count("toolcall_end"), 2, "{events:?}");
}

#[tokio::test]
async fn streams_an_explicit_assistant_error_message_as_a_terminal_error() {
    let (models, faux) = seeded_with(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(2),
            max: Some(2),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("partial")],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::Error),
                error_message: Some(String::from("upstream failed")),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    assert_eq!(
        events.iter().map(event_type).collect::<Vec<_>>(),
        ["start", "text_start", "text_delta", "text_end", "error"],
        "{events:?}"
    );
    let terminal = events.last().unwrap_or_else(|| panic!("terminal"));
    let AssistantMessageEvent::Error {
        reason,
        error_message,
    } = terminal
    else {
        panic!("error event: {terminal:?}");
    };
    assert_eq!(reason, &ovo_ai::stream::ErrorReason::Error);
    assert_eq!(error_message, "upstream failed");
}

#[tokio::test]
async fn streams_an_explicit_assistant_aborted_message_as_a_terminal_error() {
    let (models, faux) = seeded_with(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(2),
            max: Some(2),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("partial")],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::Aborted),
                error_message: Some(String::from("Request was aborted")),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let events = collect_events(stream).await;
    assert_eq!(
        events.iter().map(event_type).collect::<Vec<_>>(),
        ["start", "text_start", "text_delta", "text_end", "error"],
        "{events:?}"
    );
    let terminal = events.last().unwrap_or_else(|| panic!("terminal"));
    let AssistantMessageEvent::Error {
        reason,
        error_message,
    } = terminal
    else {
        panic!("error event: {terminal:?}");
    };
    assert_eq!(reason, &ovo_ai::stream::ErrorReason::Aborted);
    assert_eq!(error_message, "Request was aborted");
}

#[tokio::test]
async fn supports_aborting_before_the_first_chunk() {
    let (models, faux) = seeded_with(FauxOptions {
        tokens_per_second: Some(50.0),
        token_size: Some(FauxTokenSize {
            min: Some(3),
            max: Some(3),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![message_step(vec![faux_text(
        "abcdefghijklmnopqrstuvwxyz",
    )])]);
    let signal = CancellationToken::new();
    signal.cancel();
    let options = {
        let mut value = StreamOptions::default();
        value.signal = Some(signal);
        value
    };
    let stream = models.stream(faux.get_model(), &user_context("hi"), Some(options));
    let events = collect_events(stream).await;
    assert_eq!(events.len(), 1, "{events:?}");
    let AssistantMessageEvent::Error { reason, .. } = &events[0] else {
        panic!("error event: {events:?}");
    };
    assert_eq!(reason, &ovo_ai::stream::ErrorReason::Aborted);
}

#[tokio::test]
async fn supports_aborting_mid_text_stream_when_paced() {
    let (models, faux) = seeded_with(FauxOptions {
        tokens_per_second: Some(100.0),
        token_size: Some(FauxTokenSize {
            min: Some(3),
            max: Some(3),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![message_step(vec![faux_text(
        "abcdefghijklmnopqrstuvwxyz",
    )])]);
    let signal = CancellationToken::new();
    let options = {
        let mut value = StreamOptions::default();
        value.signal = Some(signal.clone());
        value
    };
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), Some(options));
    let mut types = Vec::new();
    let mut text_delta_count = 0;
    while let Some(event) = stream.next().await {
        types.push(event_type(&event));
        if matches!(event, AssistantMessageEvent::TextDelta { .. }) {
            text_delta_count += 1;
            signal.cancel();
        }
    }
    assert_eq!(text_delta_count, 1, "{types:?}");
    assert!(types.contains(&"text_start"), "{types:?}");
    assert!(types.contains(&"text_delta"), "{types:?}");
    assert!(types.contains(&"error"), "{types:?}");
    assert!(!types.contains(&"text_end"), "{types:?}");
}

#[tokio::test]
async fn supports_aborting_mid_thinking_stream_when_paced() {
    let (models, faux) = seeded_with(FauxOptions {
        tokens_per_second: Some(100.0),
        token_size: Some(FauxTokenSize {
            min: Some(3),
            max: Some(3),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_thinking("abcdefghijklmnopqrstuvwxyz")]),
    ))]);
    let signal = CancellationToken::new();
    let options = {
        let mut value = StreamOptions::default();
        value.signal = Some(signal.clone());
        value
    };
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), Some(options));
    let mut types = Vec::new();
    let mut thinking_delta_count = 0;
    while let Some(event) = stream.next().await {
        types.push(event_type(&event));
        if matches!(event, AssistantMessageEvent::ThinkingDelta { .. }) {
            thinking_delta_count += 1;
            signal.cancel();
        }
    }
    assert_eq!(thinking_delta_count, 1, "{types:?}");
    assert!(types.contains(&"thinking_start"), "{types:?}");
    assert!(types.contains(&"thinking_delta"), "{types:?}");
    assert!(types.contains(&"error"), "{types:?}");
    assert!(!types.contains(&"thinking_end"), "{types:?}");
}

#[tokio::test]
async fn supports_aborting_mid_toolcall_stream_when_paced() {
    let (models, faux) = seeded_with(FauxOptions {
        tokens_per_second: Some(100.0),
        token_size: Some(FauxTokenSize {
            min: Some(3),
            max: Some(3),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_tool_call(
                "echo",
                args(json!({"text": "abcdefghijklmnopqrstuvwxyz", "count": 123_456_789})),
                Some("tool-1"),
            )],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let signal = CancellationToken::new();
    let options = {
        let mut value = StreamOptions::default();
        value.signal = Some(signal.clone());
        value
    };
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), Some(options));
    let mut types = Vec::new();
    let mut tool_call_delta_count = 0;
    while let Some(event) = stream.next().await {
        types.push(event_type(&event));
        if matches!(event, AssistantMessageEvent::ToolcallDelta { .. }) {
            tool_call_delta_count += 1;
            signal.cancel();
        }
    }
    assert_eq!(tool_call_delta_count, 1, "{types:?}");
    assert!(types.contains(&"toolcall_start"), "{types:?}");
    assert!(types.contains(&"toolcall_delta"), "{types:?}");
    assert!(types.contains(&"error"), "{types:?}");
    assert!(!types.contains(&"toolcall_end"), "{types:?}");
}

#[tokio::test]
async fn unregisters_the_provider() {
    let (models, faux) = seeded();
    faux.set_responses(vec![message_step(vec![faux_text("hello")])]);
    models.delete_provider("faux");
    let result = models
        .complete(faux.get_model(), &user_context("hi"), None)
        .await;
    assert_eq!(result.stop_reason, StopReason::Error, "{result:?}");
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unknown provider: faux")
    );
}

#[tokio::test]
async fn mid_stream_abort_stamps_the_partial_and_keeps_response_id() {
    let (models, faux) = seeded_with(FauxOptions {
        tokens_per_second: Some(100.0),
        token_size: Some(FauxTokenSize {
            min: Some(3),
            max: Some(3),
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("abcdefghijklmnopqrstuvwxyz")],
            &FauxMessageOptions {
                response_id: Some(String::from("resp-abort")),
                timestamp: Some(1234),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let signal = CancellationToken::new();
    let options = {
        let mut value = StreamOptions::default();
        value.signal = Some(signal.clone());
        value
    };
    let before = wall_ms();
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), Some(options));
    while let Some(event) = stream.next().await {
        if matches!(event, AssistantMessageEvent::TextDelta { .. }) {
            signal.cancel();
        }
    }
    let message = stream.result().await;
    assert_eq!(message.response_id.as_deref(), Some("resp-abort"));
    assert!(
        message.timestamp >= before,
        "timestamp {} is before the request's {before}",
        message.timestamp
    );
    assert!(message.duration_ms.is_some(), "{message:?}");
}

/// `streamSimple` keeps the caller's simple options for the factory —
/// upstream's faux `stream` receives `SimpleStreamOptions` directly, so a
/// scripted response can branch on `options.reasoning` (faux.ts L519+).
#[tokio::test]
async fn factory_sees_the_simple_reasoning_option() {
    use ovo_ai::options::SimpleStreamOptions;
    use ovo_ai::types::model::ThinkingLevel;

    let (models, faux) = seeded();
    let seen = Arc::new(Mutex::new(None));
    let recorder = Arc::clone(&seen);
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
        move |_context, options, _state, _model| {
            *recorder.lock().expect("seen") = options.reasoning;
            Box::pin(async move { Ok(faux_assistant_message(vec![faux_text("ok")])) })
        },
    ))]);
    let mut options = SimpleStreamOptions::default();
    options.reasoning = Some(ThinkingLevel::High);
    let stream = models.stream_simple(faux.get_model(), &user_context("hi"), Some(options));
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    assert_eq!(*seen.lock().expect("seen"), Some(ThinkingLevel::High));
}

#[tokio::test]
async fn scripted_historical_timestamp_still_has_terminal_duration() {
    let (models, faux) = seeded_with(FauxOptions {
        frozen_now_ms: Some(1_000),
        ..FauxOptions::default()
    });
    let mut message = faux_assistant_message(vec![faux_text("fixed")]);
    message.timestamp = 1_000;
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(message))]);
    let mut stream = models.stream_simple(faux.get_model(), &user_context("hi"), None);
    while stream.next().await.is_some() {}
    let finished = stream.result().await;
    assert_eq!(finished.timestamp, 1_000);
    assert!(finished.duration_ms.is_some());
}

#[tokio::test]
async fn toolcall_signature_arrives_at_toolcall_end_not_start() {
    let (models, faux) = seeded_with(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(2),
            max: Some(2),
        }),
        ..FauxOptions::default()
    });
    let scripted_call = AssistantContentBlock::ToolCall(ovo_ai::types::content::ToolCall {
        id: String::from("tool-1"),
        name: String::from("echo"),
        arguments: args(json!({"text": "hi"})),
        thought_signature: Some(String::from("signature")),
        namespace: Some(String::from("namespace")),
        arguments_error: None,
    });
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![scripted_call],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let mut stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let mut saw_start = false;
    let mut end_has_signature = false;
    while let Some(event) = stream.next().await {
        match event {
            AssistantMessageEvent::ToolcallStart { content_index } => {
                saw_start = true;
                let AssistantContentBlock::ToolCall(partial_call) =
                    &stream.partial().content[content_index]
                else {
                    panic!("tool call partial: {:?}", stream.partial());
                };
                assert_eq!(partial_call.thought_signature, None);
                assert_eq!(partial_call.namespace, None);
            }
            AssistantMessageEvent::ToolcallEnd { tool_call, .. } => {
                end_has_signature = tool_call.thought_signature.as_deref() == Some("signature")
                    && tool_call.namespace.as_deref() == Some("namespace");
            }
            _ => {}
        }
    }
    let message = stream.result().await;
    let AssistantContentBlock::ToolCall(final_call) = &message.content[0] else {
        panic!("tool call result: {message:?}");
    };
    assert!(saw_start);
    assert!(end_has_signature);
    assert_eq!(final_call.thought_signature.as_deref(), Some("signature"));
    assert_eq!(final_call.namespace.as_deref(), Some("namespace"));
}

#[tokio::test]
async fn pending_stop_reason_ends_with_a_fresh_error_message() {
    let (models, faux) = seeded();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("partial")],
            &FauxMessageOptions {
                stop_reason: Some(StopReason::Pending),
                response_id: Some(String::from("resp-scripted")),
                ..FauxMessageOptions::default()
            },
        ),
    ))]);
    let stream = models.stream(faux.get_model(), &user_context("hi"), None);
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(
        message.error_message.as_deref(),
        Some("Faux response ended without a stop reason")
    );
    assert!(message.content.is_empty(), "{message:?}");
    assert_eq!(message.usage, ovo_ai::types::usage::Usage::default());
    assert_eq!(message.response_id, None);
}

async fn submit_deferred(
    models: &Arc<Models>,
    model: &Model,
    options: SimpleStreamOptions,
) -> DeferredHandle {
    let submitted = models
        .stream_simple(model, &user_context("submit"), Some(options))
        .result()
        .await;
    assert_eq!(submitted.stop_reason, StopReason::Deferred, "{submitted:?}");
    submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submitted deferred handle: {submitted:?}"))
}

fn deferred_submission_options() -> SimpleStreamOptions {
    let mut options = SimpleStreamOptions::default();
    options.deferred = Some(DeferredRequest::Enabled(true));
    options
}

async fn fetch_twice_with_step(
    step: FauxResponseStep,
    first_fetch_options: Option<DeferredFetchOptions>,
) -> (AssistantMessage, AssistantMessage) {
    let (models, faux) = seeded();
    faux.set_responses(vec![step]);
    let model = faux.get_model().clone();
    let handle = submit_deferred(&models, &model, deferred_submission_options()).await;
    let first = models
        .fetch_deferred(&model, &handle, first_fetch_options)
        .await;
    tokio::time::sleep(Duration::from_millis(2)).await;
    let second = models.fetch_deferred(&model, &handle, None).await;
    (first, second)
}

fn timestamped_step(timestamp: Arc<Mutex<Option<i64>>>) -> FauxResponseStep {
    FauxResponseStep::Factory(Box::new(move |_context, _options, _state, _model| {
        let timestamp = Arc::clone(&timestamp);
        Box::pin(async move {
            let timestamp = timestamp
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or_else(wall_ms);
            let mut message = faux_assistant_message(vec![faux_text("timed")]);
            message.timestamp = timestamp;
            Ok(message)
        })
    }))
}

#[tokio::test]
async fn deferred_terminal_duration_stays_absent_when_message_predates_setup() {
    let timestamp = Arc::new(Mutex::new(Some(wall_ms() - 1_000)));
    let (first, second) = fetch_twice_with_step(timestamped_step(timestamp), None).await;
    assert_eq!(first.duration_ms, None, "{first:?}");
    assert_eq!(second.duration_ms, None, "{second:?}");
}

#[tokio::test]
async fn deferred_terminal_duration_is_cached_when_message_is_timestamped_during_setup() {
    let timestamp = Arc::new(Mutex::new(None));
    let transform_timestamp = Arc::clone(&timestamp);
    let mut fetch_options = DeferredFetchOptions::default();
    fetch_options.base.transform_headers = Some(Arc::new(move |headers| {
        let transform_timestamp = Arc::clone(&transform_timestamp);
        Box::pin(async move {
            *transform_timestamp
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(wall_ms());
            tokio::time::sleep(Duration::from_millis(5)).await;
            Ok(headers)
        })
    }));
    let (first, second) =
        fetch_twice_with_step(timestamped_step(timestamp), Some(fetch_options)).await;
    assert!(first.duration_ms.is_some(), "{first:?}");
    assert_eq!(second.duration_ms, first.duration_ms, "{second:?}");
}

#[tokio::test]
async fn deferred_terminal_duration_is_cached_when_message_is_timestamped_after_setup() {
    let timestamp = Arc::new(Mutex::new(None));
    let (first, second) = fetch_twice_with_step(timestamped_step(timestamp), None).await;
    assert!(first.duration_ms.is_some(), "{first:?}");
    assert_eq!(second.duration_ms, first.duration_ms, "{second:?}");
}

async fn models_eventually_dropped(weak: &std::sync::Weak<Models>) -> bool {
    for _ in 0..50 {
        if weak.upgrade().is_none() {
            return true;
        }
        tokio::task::yield_now().await;
    }
    false
}

#[tokio::test]
async fn deferred_completion_does_not_retain_models_through_submission_hook() {
    let (models, faux) = seeded();
    faux.set_responses(vec![message_step(vec![faux_text("done")])]);
    let weak = Arc::downgrade(&models);
    let retained_models = Arc::clone(&models);
    let mut submission = deferred_submission_options();
    submission.base.on_response = Some(Arc::new(move |_metadata, _model| {
        let retained = Arc::clone(&retained_models);
        Box::pin(async move {
            drop(retained);
        })
    }));
    let model = faux.get_model().clone();
    let handle = submit_deferred(&models, &model, submission).await;
    let completed = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(completed.stop_reason, StopReason::Stop, "{completed:?}");
    models
        .cancel_deferred(&model, &handle, None)
        .await
        .unwrap_or_else(|error| panic!("cancel deferred: {error}"));
    drop(models);
    drop(faux);
    assert!(
        models_eventually_dropped(&weak).await,
        "deferred submission options must not retain the Models registry"
    );
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .event_interval(1)
        .enable_all()
        .build()
        .unwrap_or_else(|error| panic!("current-thread runtime: {error}"))
}

async fn bounded<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(2), future)
        .await
        .unwrap_or_else(|_| panic!("deferred operation timed out"))
}

#[derive(Clone, Default)]
struct GatedFactory {
    executions: Arc<AtomicUsize>,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl GatedFactory {
    fn step(&self) -> FauxResponseStep {
        let gate = self.clone();
        FauxResponseStep::Factory(Box::new(move |_, _, _, _| {
            gate.executions.fetch_add(1, Ordering::SeqCst);
            gate.started.notify_one();
            let release = Arc::clone(&gate.release);
            Box::pin(async move {
                release.notified().await;
                Ok(faux_assistant_message(vec![faux_text(
                    "original resolution",
                )]))
            })
        }))
    }
}

// A current-thread runtime returns to block_on after the producer yields.
// The response hook and subscription run in the same poll, before the
// newly spawned factory can run.
async fn park_fetch(
    models: &Arc<Models>,
    model: &Model,
    handle: &DeferredHandle,
) -> (AssistantStream, tokio::sync::oneshot::Receiver<()>) {
    let entered = Arc::new(tokio::sync::Notify::new());
    let (owner, dropped) = tokio::sync::oneshot::channel::<()>();
    let hook = Arc::clone(&entered);
    let mut options = DeferredFetchOptions::default();
    options.base.on_response = Some(Arc::new(move |_, _| {
        let _owner = &owner;
        hook.notify_one();
        Box::pin(async {})
    }));
    let stream = models.stream_deferred(model, handle, Some(options));
    bounded(entered.notified()).await;
    (stream, dropped)
}

#[test]
fn deferred_publication_is_independent_of_waiters() {
    let (models, faux) = seeded();
    let gate = GatedFactory::default();
    faux.set_responses(vec![gate.step()]);
    let model = faux.get_model();
    let a = runtime();
    let b = runtime();
    let handle = a.block_on(submit_deferred(
        &models,
        model,
        deferred_submission_options(),
    ));
    a.block_on(async {
        let (first, dropped) = park_fetch(&models, model, &handle).await;
        bounded(gate.started.notified()).await;
        drop(first);
        assert!(bounded(dropped).await.is_err(), "first producer exited");
    });
    let (second, _) = b.block_on(park_fetch(&models, model, &handle));
    gate.release.notify_one();
    let third = a.block_on(bounded(models.fetch_deferred(model, &handle, None)));
    assert_eq!(text_of(&third), "original resolution");
    let (terminals, result) = b.block_on(bounded(drain_deferred_stream(second)));
    assert_eq!(terminals.len(), 1);
    assert_eq!(result, third);
    assert_eq!(gate.executions.load(Ordering::SeqCst), 1);
}

#[test]
fn unpolled_resolution_drop_publishes_interruption() {
    assert_shutdown(false);
}

#[test]
fn interrupted_deferred_resolution_becomes_one_cached_error_terminal() {
    assert_shutdown(true);
}

fn assert_shutdown(poll_factory: bool) {
    let (models, faux) = seeded();
    let gate = GatedFactory::default();
    faux.set_responses(vec![gate.step()]);
    let model = faux.get_model();
    let first = runtime();
    let handle = first.block_on(submit_deferred(
        &models,
        model,
        deferred_submission_options(),
    ));
    let (fetch, _) = first.block_on(park_fetch(&models, model, &handle));
    if poll_factory {
        first.block_on(bounded(gate.started.notified()));
    }
    drop(fetch);
    drop(first);
    gate.release.notify_one();
    runtime().block_on(bounded(async {
        let (terminals, result) =
            drain_deferred_stream(models.stream_deferred(model, &handle, None)).await;
        assert_eq!(terminals.len(), 1, "one interruption terminal");
        assert_eq!(result.stop_reason, StopReason::Error, "{result:?}");
        assert_eq!(
            result.error_message.as_deref(),
            Some("Faux deferred response resolution was interrupted"),
            "interruption must be explicit"
        );
        assert_eq!(
            models.fetch_deferred(model, &handle, None).await,
            result,
            "cached interruption"
        );
    }));
    assert_eq!(
        gate.executions.load(Ordering::SeqCst),
        usize::from(poll_factory),
        "factory never replays"
    );
}

#[tokio::test]
async fn deferred_factory_failures_keep_distinct_cached_terminals() {
    for (panics, expected) in [
        (false, "scripted factory error"),
        (true, "Faux deferred response resolution was interrupted"),
    ] {
        let (models, faux) = seeded();
        let executions = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&executions);
        faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |_, _, _, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    assert!(!panics, "deferred factory failure");
                    Err(String::from("scripted factory error"))
                })
            },
        ))]);
        let model = faux.get_model();
        let handle = submit_deferred(&models, model, deferred_submission_options()).await;
        let fetch = || async {
            tokio::time::timeout(
                Duration::from_millis(200),
                drain_deferred_stream(models.stream_deferred(model, &handle, None)),
            )
            .await
            .expect("factory failure must not strand fetches")
        };
        let (events, first) = fetch().await;
        assert_eq!(events, [json!({"type": "error", "reason": "error"})]);
        assert_eq!(first.stop_reason, StopReason::Error);
        assert_eq!(first.error_message.as_deref(), Some(expected));
        assert_eq!(fetch().await, (events, first), "cached error snapshot");
        assert_eq!(executions.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn outstanding_deferred_resolution_survives_provider_restart_without_replay() {
    let (models, first_faux) = seeded();
    let gate = GatedFactory::default();
    first_faux.set_responses(vec![gate.step()]);
    let model = first_faux.get_model().clone();
    let handle = submit_deferred(&models, &model, deferred_submission_options()).await;
    let fetch_models = Arc::clone(&models);
    let fetch_model = model.clone();
    let fetch_handle = handle.clone();
    let pending_fetch = tokio::spawn(async move {
        fetch_models
            .fetch_deferred(&fetch_model, &fetch_handle, None)
            .await
    });
    bounded(gate.started.notified()).await;

    let replacement = faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("{e}"));
    models.set_provider(Arc::clone(&replacement.provider));
    gate.release.notify_one();
    let completed = bounded(pending_fetch)
        .await
        .unwrap_or_else(|error| panic!("first fetch join: {error}"));
    assert_eq!(completed.stop_reason, StopReason::Stop, "{completed:?}");
    assert_eq!(text_of(&completed), "original resolution");
    let retry = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(
        retry.error_message.as_deref(),
        Some(format!("Unknown faux deferred response: {}", handle.id).as_str())
    );
    assert_eq!(gate.executions.load(Ordering::SeqCst), 1);
    assert_eq!(
        first_faux.state.lock().expect("state").deferred_fetch_count,
        1
    );
    assert_eq!(
        replacement
            .state
            .lock()
            .expect("state")
            .deferred_fetch_count,
        1
    );
}

#[tokio::test]
async fn injected_deferred_ids_key_each_submission_to_its_own_step() {
    let generated = Arc::new(AtomicUsize::new(0));
    let source_generated = Arc::clone(&generated);
    let deferred_id_source = FauxDeferredIdSource::new(move || {
        let index = source_generated.fetch_add(1, Ordering::SeqCst) + 1;
        format!("injected-deferred-{index}")
    });
    let (models, faux) = seeded_with(FauxOptions {
        deferred_id_source: Some(deferred_id_source),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![
        message_step(vec![faux_text("first response")]),
        message_step(vec![faux_text("second response")]),
    ]);
    let model = faux.get_model().clone();
    let first_handle = submit_deferred(&models, &model, deferred_submission_options()).await;
    let second_handle = submit_deferred(&models, &model, deferred_submission_options()).await;
    assert_eq!(first_handle.id, "injected-deferred-1");
    assert_eq!(second_handle.id, "injected-deferred-2");
    let first = models.fetch_deferred(&model, &first_handle, None).await;
    let second = models.fetch_deferred(&model, &second_handle, None).await;
    assert_eq!(text_of(&first), "first response");
    assert_eq!(text_of(&second), "second response");
    assert_eq!(generated.load(Ordering::SeqCst), 2);
}

// D8: get_model is infallible — the models vec is private and the first
// model is kept separately.
#[test]
fn get_model_is_infallible() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("{e}"));
    let _model = faux.get_model();
    assert_eq!(faux.models().len(), 1);
}

#[tokio::test]
async fn deferred_registration_preserves_existing_handles() {
    let first = AtomicUsize::new(0);
    let (models, faux) = seeded_with(FauxOptions {
        deferred_id_source: Some(FauxDeferredIdSource::new(move || {
            if first.fetch_add(1, Ordering::SeqCst) == 0 {
                String::new()
            } else {
                "fixed".to_owned()
            }
        })),
        deferred: Some(FauxDeferredOptions {
            pending_fetches: 1,
            poll_after_ms: None,
        }),
        ..FauxOptions::default()
    });
    let model = faux.get_model();
    let reject = || async {
        faux.set_responses(vec![message_step(vec![faux_text("replacement")])]);
        let (events, result) = drain_deferred_stream(models.stream_simple(
            model,
            &user_context("duplicate"),
            Some(deferred_submission_options()),
        ))
        .await;
        assert_eq!(events.len(), 1);
        assert_eq!(result.stop_reason, StopReason::Error);
        assert!(result.deferred.is_none());
    };
    reject().await;
    faux.set_responses(vec![message_step(vec![faux_text("original")])]);
    let handle = submit_deferred(&models, model, deferred_submission_options()).await;
    let mut empty = handle.clone();
    empty.id.clear();
    assert_eq!(
        models
            .fetch_deferred(model, &empty, None)
            .await
            .error_message
            .as_deref(),
        Some("Unknown faux deferred response: ")
    );
    reject().await;
    assert_eq!(
        models
            .fetch_deferred(model, &handle, None)
            .await
            .deferred
            .as_ref(),
        Some(&handle)
    );
    reject().await;
    let answer = models.fetch_deferred(model, &handle, None).await;
    assert_eq!(text_of(&answer), "original");
    reject().await;
    assert_eq!(models.fetch_deferred(model, &handle, None).await, answer);
    models
        .cancel_deferred(model, &handle, None)
        .await
        .expect("cancel");
    reject().await;
    assert_eq!(
        models
            .fetch_deferred(model, &handle, None)
            .await
            .error_message
            .as_deref(),
        Some("Faux deferred response was cancelled: fixed")
    );
}

#[tokio::test]
async fn deferred_factory_owns_inputs_once() {
    for cancel in [false, true] {
        let (models, faux) = seeded();
        let captured = Arc::clone(&models);
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let mut options = deferred_submission_options();
        options.base.signal = Some(CancellationToken::new());
        options.base.on_response = Some(Arc::new(|_, _| Box::pin(async {})));
        options.base.on_payload = Some(Arc::new(|_, _| Box::pin(async { Ok(None) })));
        options.base.on_provider_stream_event = Some(Arc::new(|_, _| Box::pin(async {})));
        let payload = options.base.on_payload.clone().expect("payload");
        let event = options
            .base
            .on_provider_stream_event
            .clone()
            .expect("event");
        faux.set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |_, input, _, _| {
                observed.fetch_add(1, Ordering::SeqCst);
                assert!(captured.get_model("faux", "faux-1").is_some());
                assert!(input.base.signal.is_none());
                assert!(input.base.on_response.is_none());
                assert!(input.deferred.is_none());
                assert!(
                    input
                        .base
                        .on_payload
                        .as_ref()
                        .is_some_and(|hook| Arc::ptr_eq(hook, &payload))
                );
                assert!(
                    input
                        .base
                        .on_provider_stream_event
                        .as_ref()
                        .is_some_and(|hook| Arc::ptr_eq(hook, &event))
                );
                Box::pin(async { Ok(faux_assistant_message(vec![faux_text("done")])) })
            },
        ))]);
        let model = faux.get_model();
        let handle = submit_deferred(&models, model, options).await;
        if cancel {
            models
                .cancel_deferred(model, &handle, None)
                .await
                .expect("cancel");
        }
        for _ in 0..2 {
            let result = bounded(models.fetch_deferred(model, &handle, None)).await;
            assert_eq!(
                result.stop_reason,
                if cancel {
                    StopReason::Error
                } else {
                    StopReason::Stop
                }
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), usize::from(!cancel));
        let registry = Arc::downgrade(&models);
        drop(faux);
        drop(models);
        assert!(
            models_eventually_dropped(&registry).await,
            "retained factory after cancel={cancel}"
        );
    }
}

async fn wait_past(timestamp: i64) {
    bounded(async {
        while wall_ms() <= timestamp {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

async fn after_pending_fetch(
    frozen: i64,
    step: FauxResponseStep,
) -> (Arc<Models>, Model, DeferredHandle) {
    let (models, faux) = seeded_with(FauxOptions {
        frozen_now_ms: Some(frozen),
        deferred: Some(FauxDeferredOptions {
            pending_fetches: 1,
            poll_after_ms: None,
        }),
        ..FauxOptions::default()
    });
    faux.set_responses(vec![step]);
    let model = faux.get_model();
    let handle = submit_deferred(&models, model, deferred_submission_options()).await;
    let (pending_events, pending) =
        drain_deferred_stream(models.stream_deferred(model, &handle, None)).await;
    assert_eq!(
        pending_events,
        [json!({"type": "done", "reason": "deferred"})],
        "one pending terminal"
    );
    assert_eq!(pending.stop_reason, StopReason::Deferred, "{pending:?}");
    assert_eq!(
        pending.duration_ms, None,
        "pending timestamp precedes start"
    );
    (models, model.clone(), handle)
}

async fn check_malformed_deferred_result(frozen: i64) {
    let executions = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&executions);
    let step = FauxResponseStep::Factory(Box::new(move |_, _, _, _| {
        calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            let mut message = faux_assistant_message(vec![faux_text("partial")]);
            message.stop_reason = StopReason::Pending;
            Ok(message)
        })
    }));
    let (models, model, handle) = after_pending_fetch(frozen, step).await;
    assert_eq!(executions.load(Ordering::SeqCst), 0, "still pending");
    let mut stream = models.stream_deferred(&model, &handle, None);
    let mut text = String::new();
    let mut terminals = Vec::new();
    while let Some(event) = stream.next().await {
        match event {
            AssistantMessageEvent::TextDelta { delta, .. } => text.push_str(&delta),
            AssistantMessageEvent::Error { .. } | AssistantMessageEvent::Done { .. } => {
                terminals.push(event_type(&event));
            }
            _ => {}
        }
    }
    assert_eq!(terminals, ["error"], "one error terminal");
    assert_eq!(text, "partial", "deltas precede the error");
    let first = stream.result().await;
    assert_eq!(first.stop_reason, StopReason::Error, "{first:?}");
    assert_eq!(
        first.error_message.as_deref(),
        Some("Faux response ended without a stop reason"),
        "{first:?}"
    );
    assert!(first.content.is_empty(), "error replaces the partial");
    wait_past(first.timestamp).await;
    let retry = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(executions.load(Ordering::SeqCst), 1, "no replay");
    assert_eq!(retry, first, "cached malformed response");
    assert_eq!(first.duration_ms, None, "error timestamp precedes start");
}

#[tokio::test]
async fn deferred_terminal_timing_is_final() {
    let frozen = i64::MAX - 1;
    bounded(check_malformed_deferred_result(frozen)).await;
    for (reason, timestamp, explicit, expected) in [
        (StopReason::Stop, frozen - 1, None, None),
        (StopReason::Error, frozen - 1, None, None),
        (StopReason::Stop, frozen, None, Some(0)),
        (StopReason::Stop, frozen + 1, None, Some(0)),
        (StopReason::Stop, frozen - 1, Some(123), Some(123)),
        (StopReason::Stop, frozen, Some(456), Some(456)),
    ] {
        let mut message = faux_assistant_message(vec![faux_text("timed")]);
        message.stop_reason = reason;
        if reason == StopReason::Error {
            message.error_message = Some("scripted error".to_owned());
        }
        message.timestamp = timestamp;
        message.duration_ms = explicit;
        let step = FauxResponseStep::Message(Box::new(message));
        let (models, model, handle) = bounded(after_pending_fetch(frozen, step)).await;
        let (terminals, first) = bounded(drain_deferred_stream(
            models.stream_deferred(&model, &handle, None),
        ))
        .await;
        assert_eq!(terminals.len(), 1);
        assert_eq!(first.stop_reason, reason);
        assert_eq!(first.duration_ms, expected);
        assert_eq!(
            bounded(models.fetch_deferred(&model, &handle, None)).await,
            first
        );
    }

    let (models, faux) = seeded();
    let timestamp = Arc::new(Mutex::new(None));
    faux.set_responses(vec![timestamped_step(Arc::clone(&timestamp))]);
    let model = faux.get_model();
    let handle = submit_deferred(&models, model, deferred_submission_options()).await;
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let started = Arc::clone(&entered);
    let resume = Arc::clone(&release);
    let mut options = DeferredFetchOptions::default();
    options.base.transform_headers = Some(Arc::new(move |headers| {
        let resume = Arc::clone(&resume);
        started.notify_one();
        Box::pin(async move {
            resume.notified().await;
            Ok(headers)
        })
    }));
    let earlier = models.stream_deferred(model, &handle, Some(options));
    bounded(entered.notified()).await;
    let now = wall_ms();
    *timestamp.lock().expect("timestamp") = Some(now);
    wait_past(now).await;
    let winner = bounded(models.fetch_deferred(model, &handle, None)).await;
    assert_eq!(winner.duration_ms, None);
    release.notify_one();
    let (terminals, late) = bounded(drain_deferred_stream(earlier)).await;
    assert_eq!(terminals.len(), 1);
    assert_eq!(late, winner);
    assert_eq!(models.fetch_deferred(model, &handle, None).await, winner);
}

#[tokio::test]
async fn cancellation_survives_late_deferred_completion() {
    let (models, faux) = seeded();
    let gate = GatedFactory::default();
    faux.set_responses(vec![gate.step()]);
    let model = faux.get_model();
    let handle = submit_deferred(&models, model, deferred_submission_options()).await;
    let first = models.stream_deferred(model, &handle, None);
    bounded(gate.started.notified()).await;
    models
        .cancel_deferred(model, &handle, None)
        .await
        .expect("cancel");
    let cancelled = format!("Faux deferred response was cancelled: {}", handle.id);
    let retry = bounded(models.fetch_deferred(model, &handle, None)).await;
    assert_eq!(retry.error_message.as_ref(), Some(&cancelled));
    gate.release.notify_one();
    assert_eq!(
        text_of(&bounded(first.result()).await),
        "original resolution"
    );
    assert_eq!(
        models
            .fetch_deferred(model, &handle, None)
            .await
            .error_message,
        Some(cancelled)
    );
    assert_eq!(gate.executions.load(Ordering::SeqCst), 1);
}

#[test]
fn deferred_shutdown_at_queue_boundary_cannot_commit_timing() {
    // Five setup and text boundary items leave eleven slots for deltas
    // and the deferred terminal in the outer 16-item queue.
    for chunks in [9, 10, 11] {
        let idle = Arc::new(tokio::sync::Notify::new());
        let parked = Arc::clone(&idle);
        let first = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .on_thread_park(move || parked.notify_waiters())
            .build()
            .expect("first runtime");
        let (models, faux) = seeded_with(FauxOptions {
            frozen_now_ms: Some(1000),
            token_size: Some(FauxTokenSize {
                min: Some(1),
                max: Some(1),
            }),
            ..FauxOptions::default()
        });
        let text = "abcd".repeat(chunks);
        let mut message = faux_assistant_message(vec![faux_text(&text)]);
        message.timestamp = 1000;
        faux.set_responses(vec![FauxResponseStep::Message(Box::new(message))]);
        let model = faux.get_model();
        let (handle, stream) = first.block_on(bounded(async {
            let handle = submit_deferred(&models, model, deferred_submission_options()).await;
            let stream = models.stream_deferred(model, &handle, None);
            idle.notified().await;
            (handle, stream)
        }));
        drop(first);
        runtime().block_on(bounded(async {
            let (events, partial) = drain_deferred_stream(stream).await;
            assert_eq!(
                text_of(&partial),
                text,
                "{chunks} chunks reached the stalled queue"
            );
            let retry = models.fetch_deferred(model, &handle, None).await;
            if chunks == 11 {
                assert_eq!(events, Vec::<Value>::new());
                assert_eq!(partial.stop_reason, StopReason::Error, "incomplete stream");
            } else {
                assert_eq!(events.len(), 1);
                assert_eq!(partial, retry);
            }
            assert_eq!(retry.stop_reason, StopReason::Stop);
            assert_eq!(retry.duration_ms, Some(0), "{chunks} chunks");
            assert_eq!(text_of(&retry), text);
        }));
    }
}

#[tokio::test]
async fn ordinary_duration_includes_header_setup() {
    let (models, faux) = seeded();
    faux.set_responses(vec![timestamped_step(Arc::new(Mutex::new(None)))]);
    let started = Arc::new(tokio::sync::Notify::new());
    let entered = Arc::clone(&started);
    let release = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::clone(&release);
    let mut options = SimpleStreamOptions::default();
    options.base.transform_headers = Some(Arc::new(move |headers| {
        entered.notify_one();
        let resume = Arc::clone(&resume);
        Box::pin(async move {
            resume.notified().await;
            Ok(headers)
        })
    }));
    let stream = models.stream_simple(faux.get_model(), &user_context("ordinary"), Some(options));
    bounded(started.notified()).await;
    let setup = std::time::Instant::now();
    bounded(async {
        while setup.elapsed() < Duration::from_millis(20) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    release.notify_one();
    let result = bounded(stream.result()).await;
    assert_eq!(result.stop_reason, StopReason::Stop);
    assert!(result.duration_ms.is_some_and(|ms| ms >= 20), "{result:?}");
}
