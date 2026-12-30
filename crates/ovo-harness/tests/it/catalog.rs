//! `AI-CATALOG-REMOTE`: pi-compatible provider-catalog persistence and
//! offline restoration through the harness bridge.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::auth::resolve::ApiKeyAuth;
use ovo_ai::auth::resolve::AuthResolutionOverrides;
use ovo_ai::auth::types::{AuthResult, ModelAuth};
use ovo_ai::models::{
    CreateModelsOptions, Models, ModelsRefreshOptions, ModelsRefreshResult, ModelsStore,
    ProviderOrModel, create_models,
};
use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
use ovo_ai::options::{ClassifierOptions, ImagesOptions, SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::{
    BoxFuture, ModelsPublication, PersistAction, Provider, ProviderAuth, RefreshModels,
    RefreshModelsContext,
};
use ovo_ai::stream::AssistantStream;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::classifier::{ClassifierContext, ClassifierResult, ClassifierStopReason};
use ovo_ai::types::content::{TextContent, UserContentBlock};
use ovo_ai::types::images::{AssistantImages, ImagesContext, ImagesStopReason};
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::{AnyModel, ClassifierModel, ImageModel, Model, ModelsStoreEntry};
use ovo_config::CatalogStore;
use ovo_harness::agent_session::select::ModelSelectError;
use ovo_harness::providers::FileModelsStore;
use ovo_testkit::faux::{FauxModelDefinition, FauxOptions, faux_provider_with_auth};
use ovo_testkit::support::{js_value_eq, vector_cases};
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "hex length");
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).expect("hex byte"))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            write!(out, "{byte:02x}").expect("hex write");
            out
        })
}

fn store<'a>(
    stores: &'a mut HashMap<String, CatalogStore>,
    path: &Path,
    instance: Option<&str>,
) -> &'a CatalogStore {
    stores
        .entry(instance.unwrap_or("default").to_owned())
        .or_insert_with(|| CatalogStore::new(path))
}

fn entry_from_vector(value: &Value) -> ModelsStoreEntry {
    serde_json::from_value(value.clone()).expect("catalog entry")
}

fn project_entry(entry: Option<ModelsStoreEntry>) -> Value {
    let Some(entry) = entry else {
        return Value::Null;
    };
    let models = entry
        .models
        .iter()
        .map(|model| serde_json::to_value(model).expect("model json"))
        .collect::<Vec<_>>();
    json!({
        "models": models,
        "checkedAt": entry.checked_at,
        "lastModified": entry.last_modified,
        "etag": entry.etag,
    })
}

fn prepare_catalog_fixture(case: &Value, path: &Path) {
    let input = &case["input"];
    if input.get("catalogIsDirectory").and_then(Value::as_bool) == Some(true) {
        fs::create_dir(path).expect("catalog directory fixture");
    } else if let Some(seed) = input.get("seedHex").and_then(Value::as_str) {
        fs::write(path, unhex(seed)).expect("seed catalog");
    }
    if input.get("staleLock").and_then(Value::as_bool) == Some(true) {
        let mut lock_name = path.as_os_str().to_os_string();
        lock_name.push(".lock");
        let lock = PathBuf::from(lock_name);
        fs::create_dir(&lock).expect("stale lock fixture");
        fs::write(lock.join("held"), "x").expect("stale lock content");
        let modified = std::time::SystemTime::now()
            .checked_sub(Duration::from_secs(60))
            .expect("stale lock timestamp");
        let times = fs::FileTimes::new().set_modified(modified);
        fs::set_times(&lock, times).expect("stale lock mtime");
    }
}

fn file_hex(path: &Path) -> Value {
    if path.is_dir() {
        return json!("directory");
    }
    fs::read(path)
        .ok()
        .map_or(Value::Null, |bytes| json!(hex(&bytes)))
}

fn write_op(store: &CatalogStore, provider: &str, entry: &Value) -> Value {
    let entry = entry_from_vector(entry);
    if store.write(provider, &entry, || false).is_ok() {
        json!({"ok": true})
    } else {
        json!({"error": true})
    }
}

#[expect(
    clippy::needless_collect,
    reason = "every scoped writer must spawn before the first join"
)]
fn parallel_writes(path: &Path, writes: &[Value]) -> Value {
    let outcomes = std::thread::scope(|scope| {
        let handles = writes
            .iter()
            .map(|write| {
                let provider = write["provider"].as_str().expect("provider").to_owned();
                let entry = entry_from_vector(&write["entry"]);
                scope.spawn(move || {
                    let store = CatalogStore::new(path);
                    store.write(&provider, &entry, || false).is_ok()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                if handle.join().expect("catalog writer thread") {
                    json!({"ok": true})
                } else {
                    json!({"error": true})
                }
            })
            .collect::<Vec<_>>()
    });
    json!({"outcomes": outcomes})
}

fn replay_case(case: &Value, root: &Path) -> Value {
    let path = root.join("models-store.json");
    prepare_catalog_fixture(case, &path);
    let mut stores = HashMap::new();
    let mut ops = Vec::new();
    for op in case["input"]["ops"].as_array().expect("ops") {
        let instance = op.get("instance").and_then(Value::as_str);
        let provider = op.get("provider").and_then(Value::as_str);
        let result = match op["op"].as_str().expect("op name") {
            "read" => {
                let provider = provider.expect("provider");
                store(&mut stores, &path, instance)
                    .read(provider, || false)
                    .map_or_else(
                        |_| json!({"error": true}),
                        |entry| json!({"entry": project_entry(entry)}),
                    )
            }
            "write" => {
                let provider = provider.expect("provider");
                write_op(store(&mut stores, &path, instance), provider, &op["entry"])
            }
            "delete" => {
                let provider = provider.expect("provider");
                if store(&mut stores, &path, instance)
                    .delete(provider, || false)
                    .is_ok()
                {
                    json!({"ok": true})
                } else {
                    json!({"error": true})
                }
            }
            "parallelWrites" => parallel_writes(&path, op["writes"].as_array().expect("writes")),
            other => panic!("unknown op {other}"),
        };
        ops.push(result);
    }

    let mut actual = json!({"ops": ops});
    if case["input"].get("compare").and_then(Value::as_str) == Some("json") {
        let bytes = fs::read(&path).ok();
        actual["fileJson"] = bytes.as_deref().map_or(Value::Null, |bytes| {
            serde_json::from_slice(bytes).expect("catalog json")
        });
    } else {
        actual["fileHex"] = file_hex(&path);
    }
    actual
}

const REFRESH_PROVIDER: &str = "dynamic";
const EMBEDDED_MODEL: &str = "embedded";

pub(super) struct NoCommands;

impl ovo_ai::auth::config_value::CommandRunner for NoCommands {
    fn run(
        &self,
        _command: &str,
    ) -> std::pin::Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        Box::pin(async { None })
    }
}

fn refresh_model(id: &str) -> Model {
    serde_json::from_value(json!({
        "id": id,
        "name": id,
        "api": "synthetic-api",
        "provider": REFRESH_PROVIDER,
        "baseUrl": "https://catalog.test/v1",
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "reasoning": false,
        "contextWindow": 128_000,
        "maxTokens": 16_384
    }))
    .expect("refresh model")
}

fn any_chat_model(id: &str) -> AnyModel {
    AnyModel::Chat(Box::new(refresh_model(id)))
}

fn update_event(models: &[AnyModel]) -> Value {
    let ids = models
        .iter()
        .filter_map(|model| match model {
            AnyModel::Chat(model) => Some(model.id.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    json!({"event": "update", "models": ids})
}

fn store_write_event(provider: &str, entry: &ModelsStoreEntry) -> Value {
    let models = entry
        .models
        .iter()
        .filter_map(|model| match model {
            AnyModel::Chat(model) => Some(model.id.clone()),
            AnyModel::Image(model) => Some(model.id.clone()),
            AnyModel::Classifier(model) => Some(model.id.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    json!({
        "event": "store-write",
        "provider": provider,
        "models": models,
        "checkedAt": entry.checked_at,
        "lastModified": entry.last_modified,
        "etag": entry.etag,
    })
}

#[derive(Clone)]
struct RefreshGate {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    finished: Arc<Notify>,
}

impl RefreshGate {
    fn new() -> Self {
        Self {
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            finished: Arc::new(Notify::new()),
        }
    }

    fn mark_entered(&self) {
        self.entered.notify_one();
    }

    fn mark_released(&self) {
        self.release.notify_one();
    }

    fn mark_finished(&self) {
        self.finished.notify_one();
    }

    async fn wait_entered(&self) {
        self.entered.notified().await;
    }

    async fn wait_release(&self) {
        self.release.notified().await;
    }

    async fn wait_finished(&self) {
        self.finished.notified().await;
    }
}

#[derive(Clone)]
struct NetworkSpec {
    models: Vec<String>,
    checked_at: i64,
    last_modified: Option<i64>,
    etag: Option<String>,
    hold: bool,
    error: Option<String>,
}

fn network_specs(value: &Value) -> Vec<NetworkSpec> {
    value
        .as_array()
        .expect("network scripts")
        .iter()
        .map(|spec| NetworkSpec {
            models: spec["models"]
                .as_array()
                .expect("network models")
                .iter()
                .map(|id| id.as_str().expect("network model id").to_owned())
                .collect(),
            checked_at: spec["checkedAt"].as_i64().expect("checkedAt"),
            last_modified: spec["lastModified"].as_i64(),
            etag: spec["etag"].as_str().map(str::to_owned),
            hold: spec["hold"].as_bool().unwrap_or(false),
            error: spec["error"].as_str().map(str::to_owned),
        })
        .collect()
}

struct RefreshShared {
    network: Vec<NetworkSpec>,
    gates: Vec<RefreshGate>,
    next_network: AtomicUsize,
    events: Mutex<Vec<Value>>,
}

impl RefreshShared {
    fn new(network: Vec<NetworkSpec>) -> Self {
        let gates = network.iter().map(|_| RefreshGate::new()).collect();
        Self {
            network,
            gates,
            next_network: AtomicUsize::new(0),
            events: Mutex::new(Vec::new()),
        }
    }

    fn push_event(&self, event: Value) {
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(event);
    }

    fn network_calls(&self) -> usize {
        self.next_network.load(Ordering::SeqCst)
    }

    fn next_network(&self) -> usize {
        self.next_network.fetch_add(1, Ordering::SeqCst)
    }

    fn gate(&self, call: usize) -> RefreshGate {
        self.gates
            .get(call)
            .cloned()
            .unwrap_or_else(|| panic!("missing network gate {call}"))
    }
}

struct RecordingStore {
    inner: FileModelsStore,
    shared: Arc<RefreshShared>,
    write_started: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl ModelsStore for RecordingStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>> {
        Box::pin(async move { self.inner.read(provider_id, signal).await })
    }

    fn write<'a>(
        &'a self,
        provider_id: &'a str,
        entry: &'a ModelsStoreEntry,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>> {
        Box::pin(async move {
            if let Some(hook) = &self.write_started {
                hook();
            }
            if let Err(error) = self.inner.write(provider_id, entry, signal).await {
                let mut event = store_write_event(provider_id, entry);
                event["error"] = json!(true);
                self.shared.push_event(event);
                return Err(error);
            }
            self.shared
                .push_event(store_write_event(provider_id, entry));
            Ok(())
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
        signal: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, Result<(), ModelsError>> {
        Box::pin(async move {
            self.inner.delete(provider_id, signal).await?;
            self.shared.push_event(json!({
                "event": "store-delete",
                "provider": provider_id,
            }));
            Ok(())
        })
    }
}

fn ambient_auth() -> ProviderAuth {
    ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Ambient",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(Some(AuthResult {
                        auth: ModelAuth {
                            api_key: Some(secrecy::SecretString::from(String::from(
                                "current-account-key",
                            ))),
                            headers: Some(
                                json!({"cookie": "current-cookie-marker"})
                                    .as_object()
                                    .cloned()
                                    .expect("current auth headers"),
                            ),
                            ..ModelAuth::default()
                        },
                        env: None,
                        source: None,
                    }))
                })
            }),
        )),
        oauth: None,
    }
}

fn selection_provider(id: &str, checks: Vec<Result<Option<String>, String>>) -> Arc<dyn Provider> {
    let mut auth = ambient_auth();
    let checks = Mutex::new(checks.into_iter());
    auth.api_key.as_mut().expect("api key").check = Some(Arc::new(move |_| {
        let result = checks
            .lock()
            .expect("checks")
            .next()
            .expect("scheduled probe");
        Box::pin(std::future::ready(result))
    }));
    let options = FauxOptions {
        provider: Some(id.into()),
        models: vec![FauxModelDefinition {
            id: "m1".into(),
            name: None,
            reasoning: false,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        }],
        ..FauxOptions::default()
    };
    faux_provider_with_auth(options, auth)
        .expect("provider")
        .provider
}

#[tokio::test]
async fn set_model_probes_only_target_provider() {
    let temp = tempfile::tempdir().expect("tempdir");
    let session = super::runtime(temp.path(), &super::provider()).await;
    for broken_first in [false, true] {
        let available = Ok(Some("local".to_owned()));
        let failed = Err("probe failed".to_owned());
        let mut providers = [
            selection_provider("healthy", vec![available.clone(), available.clone()]),
            selection_provider("broken", vec![failed.clone()]),
        ];
        if broken_first {
            providers.reverse();
        }
        session.models().clear_providers();
        for provider in providers {
            session.models().set_provider(provider);
        }
        let selected = session.set_model("healthy", "m1").await.expect("select");
        assert_eq!(selected.provider.as_str(), "healthy");
        assert_eq!(selected.id, "m1");
        assert!(matches!(
            session.set_model("broken", "m1").await,
            Err(ModelSelectError::Availability)
        ));
        session.models().set_provider(selection_provider(
            "revoked",
            vec![available.clone(), available.clone(), Ok(None)],
        ));
        assert!(matches!(
            session.set_model("revoked", "missing").await,
            Err(ModelSelectError::NotFound(provider, id)) if provider == "revoked" && id == "missing"
        ));
        assert!(matches!(
            session.set_model("revoked", "m1").await,
            Err(ModelSelectError::NoAuth(provider, id)) if provider == "revoked" && id == "m1"
        ));
        session
            .models()
            .set_provider(selection_provider("failing", vec![available, failed]));
        assert!(matches!(
            session.set_model("failing", "m1").await,
            Err(ModelSelectError::Probe)
        ));
        assert_eq!(
            session.model().expect("unchanged").provider.as_str(),
            "healthy"
        );
    }
    session.close().await;
}

type SyntheticSnapshots = (Arc<[Model]>, Arc<[AnyModel]>);

struct SyntheticProvider {
    auth: ProviderAuth,
    baseline: Arc<[Model]>,
    snapshots: Arc<Mutex<SyntheticSnapshots>>,
    shared: Arc<RefreshShared>,
}

impl SyntheticProvider {
    fn new(shared: Arc<RefreshShared>) -> Self {
        let baseline: Arc<[Model]> = vec![refresh_model(EMBEDDED_MODEL)].into();
        let all = baseline
            .iter()
            .map(|model| AnyModel::Chat(Box::new(model.clone())))
            .collect::<Vec<_>>()
            .into();
        Self {
            auth: ambient_auth(),
            snapshots: Arc::new(Mutex::new((Arc::clone(&baseline), all))),
            baseline,
            shared,
        }
    }

    fn publish_snapshot(
        baseline: &Arc<[Model]>,
        snapshots: &Arc<Mutex<SyntheticSnapshots>>,
        dynamic: Vec<AnyModel>,
    ) {
        let mut merged = baseline.to_vec();
        for fetched in dynamic.iter().filter_map(|model| match model {
            AnyModel::Chat(model) => Some((**model).clone()),
            _ => None,
        }) {
            if let Some(index) = merged.iter().position(|model| model.id == fetched.id) {
                merged[index] = fetched;
            } else {
                merged.push(fetched);
            }
        }
        let all = merged
            .iter()
            .map(|model| AnyModel::Chat(Box::new(model.clone())))
            .collect::<Vec<_>>()
            .into();
        *snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = (merged.into(), all);
    }

    fn publish_for_test(&self, dynamic: Vec<AnyModel>) {
        Self::publish_snapshot(&self.baseline, &self.snapshots, dynamic);
    }

    fn snapshot(&self) -> SyntheticSnapshots {
        self.snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

fn noop_stream(model: &Model) -> AssistantStream {
    AssistantStream::spawn(AssistantMessage::empty(model, 0), 8, |sender| async move {
        sender
            .error(ovo_ai::stream::ErrorReason::Error, String::from("noop"))
            .await
            .ok();
    })
    .expect("noop stream")
}

impl Provider for SyntheticProvider {
    fn id(&self) -> &str {
        REFRESH_PROVIDER
    }

    fn name(&self) -> &'static str {
        "Dynamic synthetic catalog"
    }

    fn auth(&self) -> &ProviderAuth {
        &self.auth
    }

    fn get_models(&self) -> Arc<[Model]> {
        self.snapshot().0
    }

    fn get_all_models(&self) -> Arc<[AnyModel]> {
        self.snapshot().1
    }

    fn refresh_models(&self) -> Option<&dyn RefreshModels> {
        Some(self)
    }

    fn stream(
        &self,
        model: &Model,
        _context: TranscriptContext,
        _options: StreamOptions,
    ) -> AssistantStream {
        noop_stream(model)
    }

    fn stream_simple(
        &self,
        model: &Model,
        _context: TranscriptContext,
        _options: SimpleStreamOptions,
    ) -> AssistantStream {
        noop_stream(model)
    }

    fn generate_images(
        &self,
        model: &ImageModel,
        context: ImagesContext,
        options: ImagesOptions,
    ) -> Option<BoxFuture<'static, AssistantImages>> {
        Some(Box::pin(std::future::ready(AssistantImages {
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            output: context.input,
            response_id: options.session_id,
            usage: None,
            stop_reason: ImagesStopReason::Stop,
            error_message: None,
            timestamp: 0,
        })))
    }

    fn classify(
        &self,
        model: &ClassifierModel,
        context: ClassifierContext,
        options: ClassifierOptions,
    ) -> Option<BoxFuture<'static, ClassifierResult>> {
        let mut answers = context.state;
        answers.insert("session".into(), options.session_id.into());
        Some(Box::pin(std::future::ready(ClassifierResult {
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            answers,
            usage: None,
            stop_reason: ClassifierStopReason::Stop,
            error_message: None,
            timestamp: 0,
        })))
    }
}

impl RefreshModels for SyntheticProvider {
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
        let baseline = Arc::clone(&self.baseline);
        let snapshots = Arc::clone(&self.snapshots);
        let shared = Arc::clone(&self.shared);
        Box::pin(async move {
            if let Some(stored) = &context.stored {
                let restored = stored
                    .models
                    .iter()
                    .filter(|model| {
                        matches!(model, AnyModel::Chat(chat) if chat.provider.as_str() == REFRESH_PROVIDER)
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                let event = update_event(&restored);
                let restored_update = restored.clone();
                let baseline_restore = Arc::clone(&baseline);
                let snapshots_restore = Arc::clone(&snapshots);
                let shared_restore = Arc::clone(&shared);
                let published = (context.publish)(ModelsPublication {
                    persist: PersistAction::Unchanged,
                    update: Some(Box::new(move || {
                        Self::publish_snapshot(
                            &baseline_restore,
                            &snapshots_restore,
                            restored_update,
                        );
                        shared_restore.push_event(event);
                    })),
                })
                .await?;
                if !published {
                    return Ok(());
                }
            }
            if !context.allow_network {
                return Ok(());
            }

            let call = shared.next_network();
            let spec = shared
                .network
                .get(call)
                .cloned()
                .unwrap_or_else(|| panic!("missing network script {call}"));
            let gate = shared.gate(call);
            let publish = Arc::clone(&context.publish);
            let child = tokio::spawn(async move {
                let result = async {
                    shared.push_event(json!({"event": "network", "call": call + 1}));
                    gate.mark_entered();
                    if spec.hold {
                        gate.wait_release().await;
                    }
                    if let Some(error) = spec.error {
                        return Err(ModelsError::new(ModelsErrorCode::ModelSource, error));
                    }
                    let fetched = spec
                        .models
                        .iter()
                        .map(|id| any_chat_model(id))
                        .collect::<Vec<_>>();
                    let event = update_event(&fetched);
                    // Unlike createProvider's cooperative signal check, the scripted late
                    // completion reaches publish so Models' cancellation and generation
                    // guards decide it.
                    let entry = ModelsStoreEntry {
                        models: fetched.clone(),
                        checked_at: Some(spec.checked_at),
                        last_modified: spec.last_modified,
                        etag: spec.etag,
                    };
                    (publish)(ModelsPublication {
                        persist: PersistAction::Write(entry),
                        update: Some(Box::new(move || {
                            Self::publish_snapshot(&baseline, &snapshots, fetched);
                            shared.push_event(event);
                        })),
                    })
                    .await?;
                    Ok(())
                }
                .await;
                gate.mark_finished();
                result
            });
            child.await.map_err(|error| {
                ModelsError::with_cause(
                    ModelsErrorCode::ModelSource,
                    "Model catalog task failed",
                    &error.to_string(),
                )
            })?
        })
    }
}

struct RefreshRuntime {
    models: Arc<Models>,
    provider: Arc<SyntheticProvider>,
}

fn create_refresh_runtime(path: &Path, shared: &Arc<RefreshShared>) -> RefreshRuntime {
    let catalog = CatalogStore::new(path);
    let inner = FileModelsStore::new(catalog);
    let store = Arc::new(RecordingStore {
        inner,
        shared: Arc::clone(shared),
        write_started: None,
    });
    let mut options = CreateModelsOptions::default();
    options.models_store = Some(store);
    let models = create_models(options);
    let provider = Arc::new(SyntheticProvider::new(Arc::clone(shared)));
    let registered: Arc<dyn Provider> = provider.clone();
    models.set_provider(registered);
    RefreshRuntime { models, provider }
}

fn catalog_model_ids(provider: &SyntheticProvider) -> Vec<String> {
    provider
        .get_models()
        .iter()
        .map(|model| model.id.clone())
        .collect()
}

fn refresh_errors(result: &ModelsRefreshResult) -> Vec<String> {
    let mut errors = result
        .errors
        .iter()
        .map(|(provider, error)| format!("{provider}:{}", error.code.as_str()))
        .collect::<Vec<_>>();
    errors.sort();
    errors
}

fn refresh_step(
    op: &str,
    result: &ModelsRefreshResult,
    runtime: &RefreshRuntime,
    shared: &RefreshShared,
) -> Value {
    json!({
        "op": op,
        "aborted": result.aborted,
        "errors": refresh_errors(result),
        "models": catalog_model_ids(&runtime.provider),
        "networkCalls": shared.network_calls(),
    })
}

async fn replay_refresh_case(case: &Value, root: &Path) -> Value {
    let path = root.join("models-store.json");
    prepare_catalog_fixture(case, &path);
    let sequence = &case["input"]["sequence"];
    let shared = Arc::new(RefreshShared::new(network_specs(&sequence["network"])));
    let mut runtime = create_refresh_runtime(&path, &shared);
    let mut steps = Vec::new();
    for op in sequence["ops"].as_array().expect("refresh ops") {
        match op["op"].as_str().expect("refresh op name") {
            "refresh" => {
                let mut options = ModelsRefreshOptions::default();
                options.allow_network = Some(op["allowNetwork"].as_bool().unwrap_or(true));
                let result = runtime.models.refresh(options).await;
                steps.push(refresh_step("refresh", &result, &runtime, &shared));
            }
            "restart" => {
                runtime = create_refresh_runtime(&path, &shared);
                steps.push(json!({
                    "op": "restart",
                    "models": catalog_model_ids(&runtime.provider),
                    "networkCalls": shared.network_calls(),
                }));
            }
            "cancelNetwork" => {
                let call = shared.network_calls();
                let gate = shared.gate(call);
                let token = CancellationToken::new();
                let models = Arc::clone(&runtime.models);
                let refresh_token = token.clone();
                let pending = tokio::spawn(async move {
                    let mut options = ModelsRefreshOptions::default();
                    options.signal = Some(refresh_token);
                    models.refresh(options).await
                });
                gate.wait_entered().await;
                token.cancel();
                gate.mark_released();
                let result = pending.await.expect("catalog refresh task");
                gate.wait_finished().await;
                steps.push(refresh_step("cancelNetwork", &result, &runtime, &shared));
            }
            "corruptDuringNetwork" => {
                let call = shared.network_calls();
                let gate = shared.gate(call);
                let models = Arc::clone(&runtime.models);
                let pending =
                    tokio::spawn(
                        async move { models.refresh(ModelsRefreshOptions::default()).await },
                    );
                gate.wait_entered().await;
                fs::write(&path, unhex(op["seedHex"].as_str().expect("corrupt seed")))
                    .expect("corrupt catalog during network");
                shared.push_event(json!({"event": "corrupt-file"}));
                gate.mark_released();
                let result = pending.await.expect("catalog refresh task");
                gate.wait_finished().await;
                steps.push(refresh_step(
                    "corruptDuringNetwork",
                    &result,
                    &runtime,
                    &shared,
                ));
            }
            "supersedeNetwork" => {
                let first_call = shared.network_calls();
                let first_gate = shared.gate(first_call);
                let first_models = Arc::clone(&runtime.models);
                let first = tokio::spawn(async move {
                    first_models.refresh(ModelsRefreshOptions::default()).await
                });
                first_gate.wait_entered().await;
                let second_models = Arc::clone(&runtime.models);
                let second = tokio::spawn(async move {
                    second_models.refresh(ModelsRefreshOptions::default()).await
                });
                let second_result = second.await.expect("second catalog refresh");
                first_gate.mark_released();
                let first_result = first.await.expect("first catalog refresh");
                first_gate.wait_finished().await;
                steps.push(json!({
                    "op": "supersedeNetwork",
                    "firstAborted": first_result.aborted,
                    "secondAborted": second_result.aborted,
                    "firstErrors": refresh_errors(&first_result),
                    "secondErrors": refresh_errors(&second_result),
                    "models": catalog_model_ids(&runtime.provider),
                    "networkCalls": shared.network_calls(),
                }));
            }
            other => panic!("unknown refresh op {other}"),
        }
    }

    json!({
        "steps": steps,
        "events": shared
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        "fileHex": file_hex(&path),
    })
}

fn api_key_only_override() -> RefreshRuntime {
    let shared = Arc::new(RefreshShared::new(Vec::new()));
    let base = Arc::new(SyntheticProvider::new(shared));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(base.clone());
    let load = ovo_config::ModelsConfig::parse(
        r#"{"providers":{"dynamic":{"apiKey":"configured-key"}}}"#,
        Path::new("models.json"),
    );
    assert!(load.error.is_none(), "{:?}", load.error);
    let runner: Arc<dyn ovo_ai::auth::config_value::CommandRunner> = Arc::new(NoCommands);
    let cache = Arc::new(ovo_ai::auth::config_value::CommandCache::default());
    let diagnostics = ovo_harness::providers::compose_providers(
        &models,
        &load,
        &runner,
        &cache,
        &std::collections::BTreeMap::new(),
    );
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    RefreshRuntime {
        models,
        provider: base,
    }
}

#[tokio::test]
async fn providers_auth_composed_forwards_generate_images_and_classify() {
    let runtime = api_key_only_override();
    let composed = runtime
        .models
        .get_provider(REFRESH_PROVIDER)
        .expect("composed provider");
    let mut image = json!(refresh_model("draw"));
    image["type"] = json!("image");
    image["output"] = json!(["image"]);
    let image = serde_json::from_value(image).expect("image model");
    let mut classifier = json!(refresh_model("judge"));
    classifier["type"] = json!("classifier");
    let classifier = serde_json::from_value(classifier).expect("classifier model");
    let block = UserContentBlock::Text(TextContent {
        text: "sample".into(),
        text_signature: None,
    });

    for count in 1..=3 {
        let mut options = ImagesOptions::default();
        options.session_id = Some(format!("request-{count}"));
        let images = ImagesContext {
            input: vec![block.clone(); count],
        };
        let classification = ClassifierContext {
            state: std::iter::once(("count".into(), json!(count))).collect(),
            images: None,
            questions: serde_json::Map::new(),
        };
        let generated = composed
            .generate_images(&image, images.clone(), options.clone())
            .expect("image dispatch")
            .await;
        assert_eq!(generated.model, image.id);
        assert_eq!(generated.output, images.input);
        assert_eq!(generated.response_id, options.session_id);
        let result = composed
            .classify(&classifier, classification, options.clone())
            .expect("classifier dispatch")
            .await;
        assert_eq!(result.model, classifier.id);
        assert_eq!(result.answers["count"], count);
        assert_eq!(result.answers["session"], json!(options.session_id));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn api_key_only_override_reuses_snapshots_until_publication() {
    let RefreshRuntime {
        models,
        provider: base,
    } = api_key_only_override();
    let composed = models
        .get_provider(REFRESH_PROVIDER)
        .expect("composed provider");

    let first_chat = composed.get_models();
    let second_chat = composed.get_models();
    assert!(Arc::ptr_eq(&first_chat, &second_chat));
    let first_all = composed.get_all_models();
    let second_all = composed.get_all_models();
    assert!(Arc::ptr_eq(&first_all, &second_all));

    let mut refresh_options = ModelsRefreshOptions::default();
    refresh_options.allow_network = Some(false);
    let refresh = models.refresh(refresh_options).await;
    assert!(refresh.errors.is_empty(), "{:?}", refresh.errors);
    let no_op_chat = composed.get_models();
    let no_op_all = composed.get_all_models();
    assert!(Arc::ptr_eq(&first_chat, &no_op_chat));
    assert!(Arc::ptr_eq(&first_all, &no_op_all));

    base.publish_for_test(vec![any_chat_model("published")]);
    let published_chat = composed.get_models();
    assert!(!Arc::ptr_eq(&first_chat, &published_chat));
    assert!(published_chat.iter().any(|model| model.id == "published"));
    let published_all = composed.get_all_models();
    assert!(!Arc::ptr_eq(&first_all, &published_all));
    assert!(published_all.iter().any(|model| match model {
        AnyModel::Chat(model) => model.id == "published",
        _ => false,
    }));
}

#[tokio::test(flavor = "multi_thread")]
async fn poisoned_catalog_cannot_override_the_current_account() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("models-store.json");
    let mut poisoned = any_chat_model("cached-chat");
    let AnyModel::Chat(chat) = &mut poisoned else {
        panic!("chat fixture")
    };
    chat.headers = Some(
        json!({"Cookie": "cached-cookie-marker", "x-ordinary": "kept"})
            .as_object()
            .cloned()
            .expect("headers object"),
    );
    let document = json!({
        REFRESH_PROVIDER: {
            "models": [poisoned],
            "checkedAt": 1
        }
    });
    let rejected_entry: ModelsStoreEntry =
        serde_json::from_value(document[REFRESH_PROVIDER].clone()).expect("rejected entry");
    assert!(
        CatalogStore::new(&path)
            .write(REFRESH_PROVIDER, &rejected_entry, || false)
            .is_err()
    );
    assert!(
        !path.exists(),
        "a rejected write must not persist the cached cookie marker"
    );
    fs::write(
        &path,
        ovo_ai::json::to_string_pretty_exact(&document).expect("catalog json"),
    )
    .expect("poisoned catalog");

    let spec = NetworkSpec {
        hold: false,
        error: None,
        models: vec![String::from("must-not-fetch")],
        checked_at: 1,
        last_modified: None,
        etag: None,
    };
    let shared = Arc::new(RefreshShared::new(vec![spec]));
    let runtime = create_refresh_runtime(&path, &shared);
    let result = runtime
        .models
        .refresh(ModelsRefreshOptions::default())
        .await;
    assert_eq!(refresh_errors(&result), ["dynamic:model_source"]);

    let selected = runtime
        .provider
        .get_models()
        .iter()
        .find(|model| model.id == "cached-chat")
        .cloned()
        .unwrap_or_else(|| {
            runtime
                .provider
                .get_models()
                .iter()
                .find(|model| model.id == EMBEDDED_MODEL)
                .cloned()
                .expect("embedded model")
        });
    assert_eq!(selected.id, EMBEDDED_MODEL);
    let auth = runtime
        .models
        .get_auth(
            ProviderOrModel::Model(&AnyModel::Chat(Box::new(selected))),
            &AuthResolutionOverrides::default(),
        )
        .await
        .expect("current account auth")
        .expect("ambient auth");
    assert_eq!(
        auth.auth.api_key.as_ref().map(ExposeSecret::expose_secret),
        Some("current-account-key")
    );
    assert_eq!(
        auth.auth
            .headers
            .as_ref()
            .and_then(|headers| headers.get("cookie"))
            .and_then(Value::as_str),
        Some("current-cookie-marker"),
        "the current account cookie must win"
    );
    assert!(
        auth.auth
            .headers
            .as_ref()
            .is_none_or(|headers| !headers.contains_key("Cookie")),
        "cached cookie must not override the current account"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_write_waiting_for_lock_does_not_mutate_the_catalog() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("models-store.json");
    fs::write(&path, "{}").expect("initial catalog");
    let before = fs::read(&path).expect("initial bytes");
    let real = fs::canonicalize(&path).expect("canonical catalog path");
    let mut lock_name = real.as_os_str().to_os_string();
    lock_name.push(".lock");
    let lock = PathBuf::from(lock_name);

    let spec = NetworkSpec {
        hold: true,
        error: None,
        models: vec![String::from("cancelled-remote")],
        checked_at: 1,
        last_modified: None,
        etag: None,
    };
    let shared = Arc::new(RefreshShared::new(vec![spec]));
    let catalog = CatalogStore::new(&path);
    let write_started = Arc::new(Notify::new());
    let hook = {
        let lock = lock.clone();
        let write_started = Arc::clone(&write_started);
        move || {
            fs::create_dir(&lock).expect("held catalog lock");
            write_started.notify_one();
        }
    };
    let store = Arc::new(RecordingStore {
        inner: FileModelsStore::new(catalog),
        shared: Arc::clone(&shared),
        write_started: Some(Arc::new(hook)),
    });
    let mut options = CreateModelsOptions::default();
    options.models_store = Some(store);
    let models = create_models(options);
    let provider = Arc::new(SyntheticProvider::new(Arc::clone(&shared)));
    models.set_provider(provider);

    let token = CancellationToken::new();
    let pending = {
        let models = Arc::clone(&models);
        let refresh_token = token.clone();
        tokio::spawn(async move {
            let mut options = ModelsRefreshOptions::default();
            options.signal = Some(refresh_token);
            models.refresh(options).await
        })
    };
    let gate = shared.gate(0);
    gate.wait_entered().await;
    gate.mark_released();
    write_started.notified().await;
    token.cancel();
    fs::remove_dir(&lock).expect("release catalog lock");
    let result = pending.await.expect("refresh task");
    assert!(result.aborted);

    tokio::time::timeout(Duration::from_secs(2), gate.wait_finished())
        .await
        .expect("publication must finish");
    assert_eq!(
        fs::read(&path).expect("catalog bytes"),
        before,
        "cancelled queued write replaced the catalog"
    );
}

/// parity: AI-CATALOG-REMOTE
#[tokio::test(flavor = "multi_thread")]
async fn catalog_store_interop() {
    let cases = vector_cases("vectors/harness/catalog.json");
    assert_eq!(cases.len(), 22);
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let temp = tempfile::tempdir().expect("tempdir");
        let actual = if case["input"].get("sequence").is_some() {
            replay_refresh_case(case, temp.path()).await
        } else {
            replay_case(case, temp.path())
        };
        assert!(
            js_value_eq(&actual, &case["expected"]),
            "{name}\nactual:   {}\nexpected: {}",
            ovo_ai::json::to_string_pretty(&actual).expect("actual"),
            ovo_ai::json::to_string_pretty(&case["expected"]).expect("expected")
        );
    }
}

fn agent_dir_path_is_beside_models_json(root: &Path) -> PathBuf {
    ovo_config::AgentDir::new(root.join("agent")).models_store_path()
}

#[test]
fn models_store_path_is_the_pi_agent_file() {
    let temp = tempfile::tempdir().expect("tempdir");
    assert_eq!(
        agent_dir_path_is_beside_models_json(temp.path()),
        temp.path().join("agent/models-store.json")
    );
}
