// Ported from earendil-works/pi packages/ai/test/model-types.test.ts (MIT).
// Ported from earendil-works/pi packages/ai/test/models-entry.test.ts (MIT).
// Ported from earendil-works/pi packages/ai/test/models-runtime.test.ts (MIT).
//! `models-runtime.test.ts` + `model-types.test.ts` +
//! `models-entry.test.ts` — the `Models` registry, refresh loop,
//! auth resolution and provider dispatch.

/// parity: AI-MODELS-REGISTRY
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_ai::auth::resolve::{ApiKeyAuth, AuthResolutionOverrides, OAuthAuth};
use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
use ovo_ai::auth::types::{ApiKeyCredential, Credential};
use ovo_ai::auth::types::{AuthError, AuthResult, CredentialInfo, ModelAuth, OAuthCredential};
use ovo_ai::cost::{clamp_thinking_level, get_supported_thinking_levels};
use ovo_ai::identity::ClientIdentity;
use ovo_ai::models::{
    CreateModelsOptions, InMemoryModelsStore, Models, ModelsRefreshOptions, ModelsStore,
    ProviderOrModel, create_models, has_api, merge_headers, models_are_equal,
};
use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
use ovo_ai::options::{
    DeferredFetchOptions, DeferredRequest, DeferredWindow, RequestOptions, SimpleStreamOptions,
    StreamOptions,
};
use ovo_ai::provider::{
    ApiDispatch, BoxFuture, ChatApi, ModelOverlay, ModelType, ModelsPublication, PersistAction,
    Provider, ProviderAuth, ProviderSpec, RefreshModelsContext, create_provider, is_model_type,
    overlay_models,
};
use ovo_ai::stream::{AssistantStream, DoneReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::classifier::{ClassifierContext, ClassifierResult};
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::deferred::DeferredHandle;
use ovo_ai::types::images::{AssistantImages, ImagesContext};
use ovo_ai::types::model::{AnyModel, Model, ModelsStoreEntry};
use ovo_ai::types::model::{ClassifierModel, ImageModel, ModelThinkingLevel};
use ovo_testkit::faux::{
    FauxDeferredIdSource, FauxDeferredOptions, FauxOptions, FauxResponseStep,
    faux_assistant_message, faux_provider, faux_text,
};
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

/// An OAuth refresh callback that always fails — for providers whose
/// flows never reach rotation in the test.
fn failing_refresh() -> ovo_ai::auth::resolve::OauthRefresh {
    Arc::new(|_credential, _signal| {
        Box::pin(async {
            Err(ModelsError::new(
                ModelsErrorCode::Oauth,
                "refresh unavailable in this test",
            ))
        })
    })
}

fn test_model(provider: &str, id: &str) -> Model {
    serde_json::from_value(json!({
        "id": id,
        "name": id,
        "api": "test-api",
        "provider": provider,
        "baseUrl": "https://example.test/v1",
        "reasoning": false,
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 10000,
        "maxTokens": 1000,
    }))
    .unwrap_or_else(|error| panic!("test model: {error}"))
}

fn context() -> Context {
    serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi", "timestamp": 0}],
    }))
    .unwrap_or_else(|error| panic!("context: {error}"))
}

type RefreshFn =
    Arc<dyn Fn(RefreshModelsContext) -> BoxFuture<'static, Result<(), ModelsError>> + Send + Sync>;

/// `testProvider` — ambient auth, scripted model list, recording
/// stream, optional `refreshModels`/`getModels` hooks.
struct TestProvider {
    id: String,
    base_url: Option<String>,
    auth: ProviderAuth,
    models: Arc<Mutex<Vec<Model>>>,
    all_models: Option<Vec<AnyModel>>,
    refresh: Option<RefreshFn>,
    calls: Arc<Mutex<Vec<(Model, StreamOptions)>>>,
    non_chat_calls: Mutex<Vec<(String, RequestOptions)>>,
}

impl TestProvider {
    fn new(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            base_url: None,
            auth: ProviderAuth {
                api_key: Some(ApiKeyAuth::custom(
                    "Ambient",
                    Arc::new(|_| {
                        Box::pin(async {
                            Ok(Some(AuthResult {
                                auth: ModelAuth::default(),
                                env: None,
                                source: None,
                            }))
                        })
                    }),
                )),
                oauth: None,
            },
            models: Arc::new(Mutex::new(vec![test_model(id, "model-a")])),
            all_models: None,
            refresh: None,
            calls: Arc::new(Mutex::new(Vec::new())),
            non_chat_calls: Mutex::default(),
        }
    }

    fn set(self, models: &Arc<Models>) {
        models.set_provider(Arc::new(self));
    }

    fn record(&self, model: &Model, options: &StreamOptions) {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((model.clone(), options.clone()));
    }
}

impl Provider for TestProvider {
    fn id(&self) -> &str {
        &self.id
    }
    fn name(&self) -> &str {
        &self.id
    }
    fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }
    fn auth(&self) -> &ProviderAuth {
        &self.auth
    }
    fn get_models(&self) -> Arc<[Model]> {
        self.models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .into()
    }
    fn get_all_models(&self) -> Arc<[AnyModel]> {
        let models = self.all_models.clone().unwrap_or_else(|| {
            self.get_models()
                .iter()
                .map(|m| AnyModel::Chat(Box::new(m.clone())))
                .collect::<Vec<_>>()
        });
        models.into()
    }
    fn refresh_models(&self) -> Option<&dyn ovo_ai::provider::RefreshModels> {
        if self.refresh.is_some() {
            Some(self)
        } else {
            None
        }
    }
    fn stream(
        &self,
        model: &Model,
        _context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.record(model, &options);
        let mut base = faux_assistant_message(Vec::new());
        base.stop_reason = StopReason::Pending;
        AssistantStream::spawn(base, 16, |mut sender| async move {
            sender.start().await.ok();
            sender.done(DoneReason::Stop).await.ok();
        })
        .unwrap_or_else(|e| panic!("{e}"))
    }
    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.stream(model, context, options.base)
    }
    fn generate_images(
        &self,
        model: &ImageModel,
        _: ImagesContext,
        options: RequestOptions,
    ) -> Option<BoxFuture<'static, AssistantImages>> {
        self.non_chat_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((model.base_url.clone(), options));
        None
    }
    fn classify(
        &self,
        model: &ClassifierModel,
        _: ClassifierContext,
        options: RequestOptions,
    ) -> Option<BoxFuture<'static, ClassifierResult>> {
        self.non_chat_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((model.base_url.clone(), options));
        None
    }
}

impl ovo_ai::provider::RefreshModels for TestProvider {
    fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
        match &self.refresh {
            Some(f) => f(context),
            None => Box::pin(async { Ok(()) }),
        }
    }
}

fn models() -> Arc<Models> {
    create_models(CreateModelsOptions::default())
}

/// A provider that implements the trait surface by hand — the
/// `handwritten` provider from `model-types.test.ts`.
struct Handwritten {
    faux: ovo_testkit::faux::FauxProvider,
}

impl Provider for Handwritten {
    fn id(&self) -> &'static str {
        "handwritten"
    }
    fn name(&self) -> &'static str {
        "Handwritten"
    }
    fn auth(&self) -> &ProviderAuth {
        self.faux.provider.auth()
    }
    fn get_models(&self) -> Arc<[Model]> {
        self.faux.provider.get_models()
    }
    fn get_all_models(&self) -> Arc<[AnyModel]> {
        self.faux.provider.get_all_models()
    }
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.faux.provider.stream(model, context, options)
    }
    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        self.faux.provider.stream_simple(model, context, options)
    }
}

fn env_key_auth(key: Option<&str>) -> ApiKeyAuth {
    let key = key.map(str::to_owned);
    ApiKeyAuth::custom(
        "Test API key",
        Arc::new(move |input| {
            let key = key.clone();
            Box::pin(async move {
                let resolved = input
                    .credential
                    .and_then(|c| c.key.as_ref())
                    .map(|k| ExposeSecret::expose_secret(k).to_owned())
                    .or_else(|| key.clone());
                Ok(resolved.map(|found| {
                    let mut result = AuthResult {
                        auth: ModelAuth {
                            api_key: Some(secrecy::SecretString::from(found)),
                            ..ModelAuth::default()
                        },
                        env: None,
                        source: None,
                    };
                    result.source = Some(if input.credential.is_some() {
                        String::from("stored")
                    } else {
                        String::from("env")
                    });
                    result
                }))
            })
        }),
    )
}

#[tokio::test]
async fn enumerates_credential_metadata_without_exposing_secrets() {
    let credentials = InMemoryCredentialStore::new();
    credentials
        .modify(
            "api-provider",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(String::from("secret"))),
                        env: None,
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("modify: {error}"));
    let list = credentials
        .list()
        .await
        .unwrap_or_else(|error| panic!("list: {error}"));
    assert_eq!(
        list.iter()
            .map(|info| (info.provider_id.as_str(), info.type_))
            .collect::<Vec<_>>(),
        [("api-provider", "api_key")]
    );
}

#[test]
fn applies_request_wide_pricing_tiers_above_the_configured_input_threshold() {
    let mut model = test_model("openai", "gpt-5.6-sol");
    model.cost = serde_json::from_value(json!({
        "input": 5, "output": 30, "cacheRead": 0.5, "cacheWrite": 6.25,
        "tiers": [{"inputTokensAbove": 272_000, "input": 10, "output": 45, "cacheRead": 1, "cacheWrite": 12.5}],
    }))
    .unwrap_or_else(|error| panic!("cost: {error}"));
    let usage = |cache_write: u64| -> ovo_ai::types::usage::Usage {
        serde_json::from_value(json!({
            "input": 200_000, "output": 100_000, "cacheRead": 72_000,
            "cacheWrite": cache_write, "totalTokens": 372_000 + cache_write,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
        }))
        .unwrap_or_else(|error| panic!("usage: {error}"))
    };
    let mut short = usage(0);
    let cost = ovo_ai::cost::calculate_cost(&model, &mut short);
    assert_eq!(cost.input, 1.0);
    assert_eq!(cost.output, 3.0);
    assert_eq!(cost.cache_read, 0.036);
    assert_eq!(cost.cache_write, 0.0);
    let mut long = usage(1);
    let long_cost = ovo_ai::cost::calculate_cost(&model, &mut long);
    assert_eq!(long_cost.input, 2.0);
    assert_eq!(long_cost.output, 4.5);
    assert_eq!(long_cost.cache_read, 0.072);
    assert_eq!(long_cost.cache_write, 0.000_012_5);
}

#[test]
fn marks_catalog_derived_totals_as_not_provider_reported() {
    let mut usage: ovo_ai::types::usage::Usage = serde_json::from_value(json!({
        "input": 1_000_000, "output": 0, "cacheRead": 0, "cacheWrite": 0,
        "totalTokens": 1_000_000,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 9, "totalFromProvider": true},
    }))
    .unwrap_or_else(|error| panic!("usage: {error}"));
    let _ = ovo_ai::cost::calculate_cost(&test_model("openai", "gpt-5.6-sol"), &mut usage);
    assert_eq!(usage.cost.total_from_provider, Some(false));
}

#[test]
fn registers_replaces_and_deletes_providers() {
    let models = models();
    TestProvider::new("p1").set(&models);
    TestProvider::new("p2").set(&models);
    assert_eq!(
        models
            .get_providers()
            .iter()
            .map(|p| p.id().to_owned())
            .collect::<Vec<_>>(),
        ["p1", "p2"]
    );
    models.set_provider(Arc::new(TestProvider::new("p1")));
    assert!(models.get_provider("p1").is_some());
    assert_eq!(models.get_providers().len(), 2);
    models.delete_provider("p1");
    assert!(models.get_provider("p1").is_none());
    models.clear_providers();
    assert!(models.get_providers().is_empty());
}

#[test]
fn lists_and_finds_models_per_provider() {
    let models = models();
    let mut p1 = TestProvider::new("p1");
    p1.models = Arc::new(Mutex::new(vec![
        test_model("p1", "m1"),
        test_model("p1", "m2"),
    ]));
    p1.set(&models);
    let mut p2 = TestProvider::new("p2");
    p2.models = Arc::new(Mutex::new(vec![test_model("p2", "m3")]));
    p2.set(&models);
    assert_eq!(
        models
            .get_models(None)
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["m1", "m2", "m3"]
    );
    assert_eq!(
        models
            .get_models(Some("p1"))
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["m1", "m2"]
    );
    assert_eq!(models.get_models(Some("nope")), Vec::new());
    assert_eq!(
        models.get_model("p2", "m3").map(|m| m.id),
        Some(String::from("m3"))
    );
    assert!(models.get_model("p2", "missing").is_none());
    let found = models.get_model("p2", "m3").unwrap_or_else(|| panic!("m3"));
    let found = AnyModel::Chat(Box::new(found));
    assert!(!has_api(&found, "openai-completions"));
    assert!(has_api(&found, "test-api"));
}

#[tokio::test]
async fn keeps_chat_reads_independent_from_the_all_model_catalog() {
    let models = models();
    let mut provider = TestProvider::new("chat-only");
    provider.all_models = Some(Vec::new());
    models.set_provider(Arc::new(provider));
    assert_eq!(
        models
            .get_models(Some("chat-only"))
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["model-a"]
    );
    assert_eq!(
        models.get_model("chat-only", "model-a").map(|m| m.id),
        Some(String::from("model-a"))
    );
    assert_eq!(
        models
            .get_available(Some("chat-only"))
            .await
            .unwrap_or_else(|error| panic!("available: {error}"))
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["model-a"]
    );
    assert_eq!(models.get_all_models(Some("chat-only")), Vec::new());
}

#[tokio::test]
async fn refresh_updates_every_configured_dynamic_provider_and_reports_failures() {
    let list = Arc::new(Mutex::new(vec![test_model("dyn", "before")]));
    let refreshes = Arc::new(Mutex::new(0usize));
    let models = models();
    let mut dyn_provider = TestProvider::new("dyn");
    {
        let list = Arc::clone(&list);
        let refreshes = Arc::clone(&refreshes);
        dyn_provider.models = Arc::clone(&list);
        dyn_provider.refresh = Some(Arc::new(move |context| {
            let list = Arc::clone(&list);
            let refreshes = Arc::clone(&refreshes);
            Box::pin(async move {
                if !context.allow_network {
                    return Ok(());
                }
                *refreshes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                let publish = Arc::clone(&context.publish);
                publish(ModelsPublication {
                    persist: PersistAction::Unchanged,
                    update: Some(Box::new(move || {
                        *list
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            vec![test_model("dyn", "after")];
                    })),
                })
                .await
                .ok();
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(dyn_provider));
    TestProvider::new("static").set(&models);
    assert!(models.get_model("dyn", "before").is_some());
    let first = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(first.errors.is_empty());
    assert_eq!(
        *refreshes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        1
    );
    assert!(models.get_model("dyn", "after").is_some());
    assert!(models.get_model("dyn", "before").is_none());

    let mut flaky = TestProvider::new("flaky");
    flaky.refresh = Some(Arc::new(|context| {
        Box::pin(async move {
            if context.allow_network {
                return Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    "fetch failed",
                ));
            }
            Ok(())
        })
    }));
    models.set_provider(Arc::new(flaky));
    let second = models.refresh(ModelsRefreshOptions::default()).await;
    assert_eq!(
        *refreshes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        2
    );
    assert_eq!(
        second
            .errors
            .get("flaky")
            .map(ToString::to_string)
            .as_deref(),
        Some("fetch failed"),
    );
}

#[tokio::test]
async fn restricts_refresh_work_to_selected_providers() {
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let models = models();
    for id in ["one", "two"] {
        let mut provider = TestProvider::new(id);
        let calls = Arc::clone(&calls);
        provider.refresh = Some(Arc::new(move |context| {
            let calls = Arc::clone(&calls);
            Box::pin(async move {
                calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(format!(
                        "{id}:{}",
                        if context.allow_network {
                            "network"
                        } else {
                            "cache"
                        }
                    ));
                Ok(())
            })
        }));
        models.set_provider(Arc::new(provider));
    }
    let result = models
        .refresh({
            let mut value = ModelsRefreshOptions::default();
            value.providers = Some(vec![String::from("two"), String::from("unknown")]);
            value
        })
        .await;
    assert!(result.errors.is_empty());
    assert_eq!(
        *calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        ["two:cache", "two:network"]
    );
}

#[tokio::test]
async fn persists_dynamic_catalogs_and_restores_them_without_network_access() {
    let store: Arc<dyn ModelsStore> = Arc::new(InMemoryModelsStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.models_store = Some(Arc::clone(&store));
        value
    });
    let mut provider = TestProvider::new("dynamic");
    provider.refresh = Some(Arc::new(|context| {
        Box::pin(async move {
            if !context.allow_network {
                return Ok(());
            }
            (context.publish)(ModelsPublication {
                persist: PersistAction::Write(ModelsStoreEntry {
                    models: vec![AnyModel::Chat(Box::new(test_model("dynamic", "fetched")))],
                    checked_at: Some(0),
                    last_modified: None,
                    etag: None,
                }),
                update: None,
            })
            .await
            .ok();
            Ok(())
        })
    }));
    provider.models = Arc::new(Mutex::new(Vec::new()));
    provider.all_models = Some(Vec::new());
    models.set_provider(Arc::new(provider));
    let online = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(online.errors.is_empty(), "{:?}", online.errors);
}

#[tokio::test]
async fn passes_the_registered_providers_base_url_to_refresh_models() {
    let base_urls = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let models = models();
    let mut provider = TestProvider::new("dynamic");
    provider.base_url = Some(String::from("https://regional.example.test/v1"));
    let recorded_urls = Arc::clone(&base_urls);
    provider.refresh = Some(Arc::new(move |context| {
        let urls = Arc::clone(&recorded_urls);
        Box::pin(async move {
            urls.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(context.base_url.clone());
            Ok(())
        })
    }));
    models.set_provider(Arc::new(provider));
    models.refresh(ModelsRefreshOptions::default()).await;
    assert_eq!(
        *base_urls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        [
            Some(String::from("https://regional.example.test/v1")),
            Some(String::from("https://regional.example.test/v1"))
        ]
    );
}

#[tokio::test]
async fn always_gives_providers_a_concrete_signal() {
    let received = Arc::new(Mutex::new(None::<bool>));
    let models = models();
    let mut provider = TestProvider::new("dynamic");
    let received_flag = Arc::clone(&received);
    provider.refresh = Some(Arc::new(move |context| {
        let flag = Arc::clone(&received_flag);
        Box::pin(async move {
            *flag
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(context.signal.is_cancelled());
            Ok(())
        })
    }));
    models.set_provider(Arc::new(provider));
    let result = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(!result.aborted);
    assert_eq!(
        *received
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        Some(false)
    );
}

#[tokio::test]
async fn returns_aborted_state_without_reporting_cancellation_as_a_provider_error() {
    let controller = CancellationToken::new();
    let models = models();
    let mut provider = TestProvider::new("dynamic");
    let abort_token = controller.clone();
    provider.refresh = Some(Arc::new(move |context| {
        let abort = abort_token.clone();
        Box::pin(async move {
            abort.cancel();
            let _ = context;
            Ok(())
        })
    }));
    models.set_provider(Arc::new(provider));
    let result = models
        .refresh({
            let mut value = ModelsRefreshOptions::default();
            value.signal = Some(controller);
            value
        })
        .await;
    assert!(result.aborted);
    assert!(result.errors.is_empty());
}

#[tokio::test]
async fn produces_an_error_stream_for_unknown_providers_instead_of_throwing() {
    let models = models();
    let result = models
        .complete_simple(&test_model("ghost", "model-a"), &context(), None)
        .await;
    assert_eq!(result.stop_reason, StopReason::Error);
    assert_eq!(
        result.error_message.as_deref(),
        Some("Unknown provider: ghost")
    );
}

#[tokio::test]
async fn streams_through_the_provider() {
    let models = models();
    TestProvider::new("p1").set(&models);
    let model = test_model("p1", "model-a");
    let mut stream = models.stream_simple(&model, &context(), None);
    let mut types = Vec::new();
    while let Some(event) = stream.next().await {
        types.push(match event {
            ovo_ai::stream::AssistantMessageEvent::Start => "start",
            ovo_ai::stream::AssistantMessageEvent::Done { .. } => "done",
            other => panic!("unexpected event: {other:?}"),
        });
    }
    assert_eq!(types, ["start", "done"]);
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Stop);
}

/// `lazyStream`'s aborted setup (api/lazy.ts): an already-aborted signal fails
/// auth resolution before the provider is ever called; the terminal message is
/// the zero-usage `aborted` skeleton carrying the signal's default reason.
#[tokio::test]
async fn pre_aborted_signal_never_reaches_the_provider() {
    let models = models();
    let provider = TestProvider::new("p1");
    let calls = Arc::clone(&provider.calls);
    provider.set(&models);
    let model = test_model("p1", "model-a");
    let signal = CancellationToken::new();
    signal.cancel();
    let mut options = SimpleStreamOptions::default();
    options.base.signal = Some(signal);
    let stream = models.stream_simple(&model, &context(), Some(options));
    let message = stream.result().await;
    assert_eq!(message.stop_reason, StopReason::Aborted);
    assert_eq!(
        message.error_message.as_deref(),
        Some("This operation was aborted")
    );
    assert_eq!(message.usage.total_tokens, 0);
    assert_eq!(message.content.len(), 0);
    assert!(calls.lock().expect("calls").is_empty());
}

#[tokio::test]
async fn work_through_a_handwritten_provider() {
    let faux = faux_provider(FauxOptions {
        provider: Some(String::from("handwritten")),
        ..FauxOptions::default()
    })
    .unwrap_or_else(|error| panic!("faux provider: {error}"));
    let models = models();
    let handwritten = Handwritten { faux };
    let faux_models = handwritten.faux.models().to_vec();
    models.set_provider(Arc::new(handwritten));
    let model = models
        .get_model("handwritten", "faux-1")
        .unwrap_or_else(|| panic!("model"));
    let found = AnyModel::Chat(Box::new(model));
    assert!(has_api(&found, "faux"));
    // `modelsAreEqual` — same chat model true, image type false.
    let image: AnyModel = serde_json::from_value(json!({
        "type": "image", "id": "faux-1", "name": "faux-1",
        "api": "test-images", "provider": "handwritten",
        "baseUrl": "https://example.test/v1", "input": ["text"], "output": ["image"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }))
    .unwrap_or_else(|error| panic!("image model: {error}"));
    assert!(!models_are_equal(&found, &image));
    assert_eq!(
        models
            .get_models_of_type(ModelType::Chat, Some("handwritten"))
            .len(),
        1
    );
    assert_eq!(models.get_all_models(Some("handwritten")).len(), 1);
    assert_eq!(
        models.get_models_of_type(ModelType::Image, Some("handwritten")),
        Vec::new()
    );
    let _ = faux_models;
}

#[test]
fn narrow_mixed_lists_with_is_model_type() {
    let chat = AnyModel::Chat(Box::new(test_model("p", "c")));
    let image: AnyModel = serde_json::from_value(json!({
        "type": "image",
        "id": "i",
        "name": "i",
        "api": "test-images",
        "provider": "p",
        "baseUrl": "https://example.test/v1",
        "input": ["text"],
        "output": ["image"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }))
    .unwrap_or_else(|error| panic!("image model: {error}"));
    let mixed = [
        chat,
        AnyModel::Chat(Box::new(test_model("p", "typed"))),
        image,
    ];
    assert_eq!(
        mixed
            .iter()
            .filter(|m| is_model_type(m, ModelType::Chat))
            .count(),
        2
    );
    assert_eq!(
        mixed
            .iter()
            .filter(|m| is_model_type(m, ModelType::Image))
            .count(),
        1
    );
    assert_eq!(
        mixed
            .iter()
            .filter(|m| is_model_type(m, ModelType::Classifier))
            .count(),
        0
    );
}

#[tokio::test]
async fn lightweight_models_entry_runs_a_faux_completion() {
    let models = models();
    assert_eq!(models.get_models(None), Vec::new());
    assert!(matches!(models.get_providers().as_slice(), []));
    let faux = faux_provider(FauxOptions::default())
        .unwrap_or_else(|error| panic!("faux provider: {error}"));
    models.set_provider(Arc::clone(&faux.provider));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("OK")]),
    ))]);
    let response = models
        .complete_simple(faux.get_model(), &context(), None)
        .await;
    assert_eq!(response.stop_reason, StopReason::Stop);
    assert_eq!(response.content, vec![faux_text("OK")]);
}

#[tokio::test]
async fn merges_resolved_auth_into_stream_options_explicit_options_win() {
    let models = models();
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Test",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(Some(AuthResult {
                        auth: ModelAuth {
                            api_key: Some(secrecy::SecretString::from(String::from(
                                "resolved-key",
                            ))),
                            headers: Some(
                                json!({"Authorization": "Bearer resolved-key", "x-a": "auth", "x-b": "auth"})
                                    .as_object()
                                    .cloned()
                                    .unwrap_or_default(),
                            ),
                            base_url: Some(String::from("https://auth.test/v1")),
                        },
                        env: None,
                        source: None,
                    }))
                })
            }),
        )),
        oauth: None,
    };
    let calls = Arc::clone(&provider.calls);
    models.set_provider(Arc::new(provider));
    let model = test_model("p1", "model-a");
    let mut options = SimpleStreamOptions::default();
    options.base.api_key = Some(secrecy::SecretString::from(String::from("explicit-key")));
    options.base.headers = Some(
        json!({"authorization": "Explicit token", "x-b": "explicit"})
            .as_object()
            .cloned()
            .unwrap_or_default(),
    );
    let first_result = models
        .complete_simple(&model, &context(), Some(options))
        .await;
    assert_eq!(first_result.stop_reason, StopReason::Stop);
    let (applied_base_url, sent_api_key, sent_headers) = {
        let recorded = calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            recorded[0].0.base_url.clone(),
            recorded[0].1.api_key.clone(),
            recorded[0].1.headers.clone(),
        )
    };
    assert_eq!(
        sent_api_key.as_ref().map(ExposeSecret::expose_secret),
        Some("explicit-key")
    );
    let headers = sent_headers.as_ref().expect("headers");
    assert_eq!(
        headers.get("authorization").and_then(Value::as_str),
        Some("Explicit token")
    );
    assert_eq!(headers.get("x-a").and_then(Value::as_str), Some("auth"));
    assert_eq!(headers.get("x-b").and_then(Value::as_str), Some("explicit"));
    assert_eq!(applied_base_url, "https://auth.test/v1");
    let second_result = models.complete_simple(&model, &context(), None).await;
    assert_eq!(second_result.stop_reason, StopReason::Stop);
    let recorded = calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        recorded[1]
            .1
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("resolved-key")
    );
}

#[tokio::test]
async fn uses_explicit_request_api_key_and_env_during_provider_auth_resolution() {
    let models = models();
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Scoped",
            Arc::new(|input| {
                Box::pin(async move {
                    let account = input
                        .credential
                        .and_then(|c| c.env.as_ref())
                        .and_then(|e| e.get("ACCOUNT_ID"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| input.env.get("ACCOUNT_ID"));
                    let key = input
                        .credential
                        .and_then(|c| c.key.as_ref())
                        .map(|k| ExposeSecret::expose_secret(k).to_owned());
                    Ok(match (key, account) {
                        (Some(key), Some(account)) => Some(AuthResult {
                            auth: ModelAuth {
                                api_key: Some(secrecy::SecretString::from(key)),
                                base_url: Some(format!("https://example.test/{account}")),
                                ..ModelAuth::default()
                            },
                            env: Some(
                                json!({"ACCOUNT_ID": account})
                                    .as_object()
                                    .cloned()
                                    .unwrap_or_default(),
                            ),
                            source: None,
                        }),
                        _ => None,
                    })
                })
            }),
        )),
        oauth: None,
    };
    let calls = Arc::clone(&provider.calls);
    models.set_provider(Arc::new(provider));
    let model = test_model("p1", "model-a");
    let mut options = SimpleStreamOptions::default();
    options.base.api_key = Some(secrecy::SecretString::from(String::from("explicit-key")));
    options.base.env = Some(
        json!({"ACCOUNT_ID": "acct"})
            .as_object()
            .cloned()
            .unwrap_or_default(),
    );
    models
        .complete_simple(&model, &context(), Some(options))
        .await;
    let recorded = calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(recorded[0].0.base_url, "https://example.test/acct");
    assert_eq!(
        recorded[0]
            .1
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("explicit-key")
    );
    let env = recorded[0].1.env.as_ref().expect("env");
    assert_eq!(env.get("ACCOUNT_ID").and_then(Value::as_str), Some("acct"));
    drop(recorded);
}

/// A `ModelsStore` backed by a shared `Option<ModelsStoreEntry>` cell.
struct CellStore {
    entry: Arc<Mutex<Option<ModelsStoreEntry>>>,
}

impl ModelsStore for CellStore {
    fn read<'a>(
        &'a self,
        _id: &'a str,
        _signal: Option<&'a CancellationToken>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<ModelsStoreEntry>, ModelsError>> + Send + 'a>>
    {
        let entry = Arc::clone(&self.entry);
        Box::pin(async move {
            Ok(entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone())
        })
    }
    fn write<'a>(
        &'a self,
        _id: &'a str,
        entry: &'a ModelsStoreEntry,
        _signal: Option<&'a CancellationToken>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ModelsError>> + Send + 'a>> {
        let cell = Arc::clone(&self.entry);
        let entry = entry.clone();
        Box::pin(async move {
            *cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(entry);
            Ok(())
        })
    }
    fn delete<'a>(
        &'a self,
        _id: &'a str,
        _signal: Option<&'a CancellationToken>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ModelsError>> + Send + 'a>> {
        let cell = Arc::clone(&self.entry);
        Box::pin(async move {
            *cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            Ok(())
        })
    }
}

#[tokio::test]
async fn restores_cached_models_before_waiting_for_network_auth() {
    let store: Arc<dyn ModelsStore> = Arc::new(InMemoryModelsStore::new());
    ModelsStore::write(
        store.as_ref(),
        "dynamic",
        &ModelsStoreEntry {
            models: vec![AnyModel::Chat(Box::new(test_model("dynamic", "cached")))],
            checked_at: Some(0),
            last_modified: None,
            etag: None,
        },
        None,
    )
    .await
    .unwrap_or_else(|error| panic!("seed store: {error}"));
    let (auth_started_tx, auth_started) = tokio::sync::oneshot::channel::<()>();
    let (finish_auth_tx, _finish_auth) = tokio::sync::oneshot::channel::<()>();
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.models_store = Some(Arc::clone(&store));
        value
    });
    let provider_models = Arc::new(Mutex::new(Vec::<Model>::new()));
    let mut provider = TestProvider::new("dynamic");
    provider.models = Arc::clone(&provider_models);
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Blocked auth",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(Some(AuthResult {
                        auth: ModelAuth {
                            api_key: Some(secrecy::SecretString::from(String::from("key"))),
                            ..ModelAuth::default()
                        },
                        env: None,
                        source: None,
                    }))
                })
            }),
        )),
        oauth: None,
    };
    let auth_started2 = Arc::new(Mutex::new(Some(auth_started_tx)));
    provider.refresh = Some(Arc::new(move |context| {
        let provider_models = Arc::clone(&provider_models);
        let auth_started2 = Arc::clone(&auth_started2);
        Box::pin(async move {
            if context.allow_network {
                let mark = auth_started2
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(tx) = mark {
                    let _sent = tx.send(());
                }
                // Blocked like upstream's `blockedAuth` — the abort
                // must end the wait.
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                return Ok(());
            }
            // `createProvider`'s `refreshModels` republishes the
            // stored catalog during the offline phase.
            if let Some(stored) = &context.stored {
                let cached: Vec<Model> = stored
                    .models
                    .iter()
                    .filter_map(|m| match m {
                        AnyModel::Chat(m) => Some((**m).clone()),
                        _ => None,
                    })
                    .collect();
                (context.publish)(ModelsPublication {
                    persist: PersistAction::Unchanged,
                    update: Some(Box::new(move || {
                        *provider_models
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = cached;
                    })),
                })
                .await
                .ok();
            }
            Ok(())
        })
    }));
    models.set_provider(Arc::new(provider));
    let controller = CancellationToken::new();
    let models2 = Arc::clone(&models);
    let controller2 = controller.clone();
    let pending = tokio::spawn(async move {
        models2
            .refresh({
                let mut value = ModelsRefreshOptions::default();
                value.providers = Some(vec![String::from("dynamic")]);
                value.signal = Some(controller2);
                value
            })
            .await
    });
    auth_started
        .await
        .unwrap_or_else(|e| panic!("auth started: {e}"));
    // The stored catalog is visible before auth/network finishes.
    assert!(models.get_model("dynamic", "cached").is_some());
    controller.cancel();
    let result = pending.await.unwrap_or_else(|e| panic!("join: {e}"));
    assert!(result.aborted);
    let _sent = finish_auth_tx.send(());
}

#[tokio::test]
async fn lets_providers_choose_persistent_deletion_and_ephemeral_publication() {
    let entry = Arc::new(Mutex::new(Some(ModelsStoreEntry {
        models: vec![AnyModel::Chat(Box::new(test_model("dynamic", "stored")))],
        checked_at: Some(0),
        last_modified: None,
        etag: None,
    })));
    let store: Arc<dyn ModelsStore> = Arc::new(CellStore {
        entry: Arc::clone(&entry),
    });
    let state = Arc::new(Mutex::new(String::from("initial")));
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.models_store = Some(Arc::clone(&store));
        value
    });
    let mut provider = TestProvider::new("dynamic");
    let state2 = Arc::clone(&state);
    let entry2 = Arc::clone(&entry);
    provider.refresh = Some(Arc::new(move |context| {
        let shared_state = Arc::clone(&state2);
        let shared_entry = Arc::clone(&entry2);
        Box::pin(async move {
            assert_eq!(
                context
                    .stored
                    .as_ref()
                    .and_then(|e| e.models.first())
                    .map(|m| match m {
                        AnyModel::Chat(m) => m.id.clone(),
                        _ => String::new(),
                    })
                    .as_deref(),
                Some("stored")
            );
            let state3 = Arc::clone(&shared_state);
            let entry3 = Arc::clone(&shared_entry);
            (context.publish)(ModelsPublication {
                persist: PersistAction::Delete,
                update: Some(Box::new(move || {
                    assert!(
                        entry3
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .is_none()
                    );
                    *state3
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        String::from("deleted");
                })),
            })
            .await
            .ok();
            let state4 = Arc::clone(&shared_state);
            (context.publish)(ModelsPublication {
                persist: PersistAction::Unchanged,
                update: Some(Box::new(move || {
                    *state4
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        String::from("ephemeral");
                })),
            })
            .await
            .ok();
            Ok(())
        })
    }));
    models.set_provider(Arc::new(provider));
    let result = models
        .refresh({
            let mut value = ModelsRefreshOptions::default();
            value.allow_network = Some(false);
            value
        })
        .await;
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(
        entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_none()
    );
    assert_eq!(
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_str(),
        "ephemeral"
    );
}

#[tokio::test]
async fn rejects_late_publication_from_a_superseded_provider() {
    let store: Arc<dyn ModelsStore> = Arc::new(InMemoryModelsStore::new());
    let state = Arc::new(Mutex::new(String::from("initial")));
    let calls = Arc::new(Mutex::new(0usize));
    let (first_started_tx, first_started) = tokio::sync::oneshot::channel::<()>();
    let (finish_first_tx, finish_first) = tokio::sync::oneshot::channel::<()>();
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.models_store = Some(Arc::clone(&store));
        value
    });
    let mut provider = TestProvider::new("dynamic");
    {
        let state = Arc::clone(&state);
        let calls = Arc::clone(&calls);
        let started = Arc::new(Mutex::new(Some(first_started_tx)));
        let _finish_first = Mutex::new(Some(finish_first));
        provider.refresh = Some(Arc::new(move |context| {
            let state = Arc::clone(&state);
            let calls = Arc::clone(&calls);
            let first_mark = Arc::clone(&started);
            Box::pin(async move {
                if !context.allow_network {
                    return Ok(());
                }
                *calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                let current = *calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let maybe_tx = first_mark
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if current == 1
                    && let Some(tx) = maybe_tx
                {
                    let _sent = tx.send(());
                    // Block the first refresh until the second
                    // supersedes it (the select! on the signal lets
                    // `refresh` return anyway).
                    tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                }
                let value = format!("generation-{current}");
                let state = Arc::clone(&state);
                (context.publish)(ModelsPublication {
                    persist: PersistAction::Write(ModelsStoreEntry {
                        models: vec![AnyModel::Chat(Box::new(test_model("dynamic", &value)))],
                        checked_at: Some(0),
                        last_modified: None,
                        etag: None,
                    }),
                    update: Some(Box::new(move || {
                        *state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = value;
                    })),
                })
                .await
                .ok();
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(provider));
    let m2 = Arc::clone(&models);
    let first = tokio::spawn(async move {
        m2.refresh({
            let mut value = ModelsRefreshOptions::default();
            value.providers = Some(vec![String::from("dynamic")]);
            value
        })
        .await
    });
    first_started.await.unwrap_or_else(|e| panic!("first: {e}"));
    let second = models
        .refresh({
            let mut value = ModelsRefreshOptions::default();
            value.providers = Some(vec![String::from("dynamic")]);
            value
        })
        .await;
    let _joined = first.await;
    let _sent = finish_first_tx.send(());
    assert!(second.errors.is_empty());
    assert_eq!(
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_str(),
        "generation-2"
    );
    let stored = ModelsStore::read(store.as_ref(), "dynamic", None)
        .await
        .unwrap_or_else(|e| panic!("store: {e}"));
    let id = stored.and_then(|e| {
        e.models.first().map(|m| match m {
            AnyModel::Chat(m) => m.id.clone(),
            _ => String::new(),
        })
    });
    assert_eq!(id.as_deref(), Some("generation-2"));
}

#[tokio::test]
async fn stops_waiting_on_abort_when_a_provider_ignores_its_signal() {
    let controller = CancellationToken::new();
    let (started_tx, started) = tokio::sync::oneshot::channel::<()>();
    let models = models();
    let mut provider = TestProvider::new("dynamic");
    {
        let mark = Mutex::new(Some(started_tx));
        let calls = Arc::new(Mutex::new(0usize));
        provider.refresh = Some(Arc::new(move |_context| {
            let maybe_started = mark
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            let calls = Arc::clone(&calls);
            Box::pin(async move {
                *calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                if *calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    != 1
                {
                    return Ok(());
                }
                if let Some(tx) = maybe_started {
                    let _sent = tx.send(());
                }
                // The provider never honours the signal.
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(provider));
    let m2 = Arc::clone(&models);
    let c2 = controller.clone();
    let pending = tokio::spawn(async move {
        m2.refresh({
            let mut value = ModelsRefreshOptions::default();
            value.signal = Some(c2);
            value
        })
        .await
    });
    started.await.unwrap_or_else(|e| panic!("started: {e}"));
    controller.cancel();
    let result = pending.await.unwrap_or_else(|e| panic!("join: {e}"));
    assert!(result.aborted);
    assert!(result.errors.is_empty());
}

#[tokio::test]
async fn passes_effective_api_key_credentials_and_refresh_options() {
    let effective = Arc::new(Mutex::new(None::<Credential>));
    let force = Arc::new(Mutex::new(false));
    let unconfigured = Arc::new(Mutex::new(0usize));
    let models = models();
    let mut configured = TestProvider::new("configured");
    configured.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("ambient-key"))),
        oauth: None,
    };
    {
        let effective = Arc::clone(&effective);
        let force = Arc::clone(&force);
        configured.refresh = Some(Arc::new(move |context| {
            let effective = Arc::clone(&effective);
            let force = Arc::clone(&force);
            Box::pin(async move {
                if !context.allow_network {
                    return Ok(());
                }
                *effective
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    context.credential.clone();
                *force
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    context.force.unwrap_or(false);
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(configured));
    let mut missing = TestProvider::new("unconfigured");
    missing.auth = ProviderAuth {
        api_key: Some(env_key_auth(None)),
        oauth: None,
    };
    {
        let unconfigured = Arc::clone(&unconfigured);
        missing.refresh = Some(Arc::new(move |context| {
            let unconfigured = Arc::clone(&unconfigured);
            Box::pin(async move {
                if context.allow_network {
                    *unconfigured
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                }
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(missing));
    models
        .refresh({
            let mut value = ModelsRefreshOptions::default();
            value.force = Some(true);
            value
        })
        .await;
    let credential = effective
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match credential {
        Some(Credential::ApiKey(c)) => {
            assert_eq!(
                c.key
                    .as_ref()
                    .map(|k| ExposeSecret::expose_secret(k).to_owned())
                    .as_deref(),
                Some("ambient-key")
            );
            assert!(c.env.is_none());
        }
        other => panic!("credential: {other:?}"),
    }
    assert!(
        *force
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    );
    assert_eq!(
        *unconfigured
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        0
    );
}

#[tokio::test]
async fn resolves_auth_stored_credential_owns_the_provider() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::clone(&credentials));
        value
    });
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("env-key"))),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    let model = test_model("p1", "model-a");
    let any = AnyModel::Chat(Box::new(model));
    let resolution = models
        .get_auth(
            ProviderOrModel::Model(&any),
            &AuthResolutionOverrides::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("get_auth: {e}"));
    assert_eq!(
        resolution
            .and_then(|r| r.auth.api_key)
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("env-key")
    );
    let overrides = AuthResolutionOverrides {
        api_key: Some(secrecy::SecretString::from(String::from("explicit-key"))),
        ..AuthResolutionOverrides::default()
    };
    let explicit_resolution = models
        .get_auth(ProviderOrModel::Model(&any), &overrides)
        .await
        .unwrap_or_else(|e| panic!("get_auth: {e}"));
    assert_eq!(
        explicit_resolution
            .and_then(|r| r.auth.api_key)
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("explicit-key")
    );
    credentials
        .modify(
            "p1",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(String::from("stored-key"))),
                        env: None,
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("modify: {e}"));
    let stored_resolution = models
        .get_auth(
            ProviderOrModel::Id("p1"),
            &AuthResolutionOverrides::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("get_auth: {e}"));
    let stored_resolution = stored_resolution.unwrap_or_else(|| panic!("resolution"));
    assert_eq!(
        stored_resolution
            .auth
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("stored-key")
    );
    assert_eq!(stored_resolution.source.as_deref(), Some("stored"));
}

#[derive(Default)]
struct CountingStore {
    inner: Arc<InMemoryCredentialStore>,
    reads: Mutex<Vec<String>>,
}

impl CountingStore {
    fn take_reads(&self) -> Vec<String> {
        let mut reads = std::mem::take(
            &mut *self
                .reads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        reads.sort();
        reads
    }
}

impl CredentialStore for CountingStore {
    fn read<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        self.reads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(id.to_owned());
        self.inner.read(id)
    }

    fn list(&self) -> BoxFuture<'_, Result<Vec<CredentialInfo>, AuthError>> {
        self.inner.list()
    }

    fn mutate<'a>(
        &'a self,
        id: &'a str,
        mutation: ovo_ai::auth::store::CredentialMutation,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        self.inner.mutate(id, mutation)
    }

    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), AuthError>> {
        self.inner.delete(id)
    }
}

#[tokio::test]
async fn check_auth_and_get_available_read_credential_store_once_per_provider() {
    let store = Arc::new(CountingStore::default());
    let mut options = CreateModelsOptions::default();
    options.credentials = Some(Arc::<CountingStore>::clone(&store));
    let models = create_models(options);
    let http = codex_http();
    let ids = ["ambient", "missing", "oauth", "stored"];
    for id in ids {
        let mut provider = TestProvider::new(id);
        provider.auth.api_key = Some(env_key_auth((id == "ambient").then_some("test")));
        provider.auth.oauth = Some(ovo_ai::auth::resolve::openai_codex_oauth(
            &http,
            &ovo_ai::auth::system_clock(),
        ));
        provider.set(&models);
    }
    store_api_key_account(&store.inner, "stored", "first", "test").await;
    store
        .inner
        .modify(
            "oauth",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::OAuth(OAuthCredential {
                        access: "test".into(),
                        refresh: "test".into(),
                        expires: 0.0,
                        extra: Map::new(),
                        key_order: vec![],
                    })))
                })
            }),
        )
        .await
        .unwrap();

    for (id, expected) in ids
        .into_iter()
        .zip([Some("env"), None, Some("OAuth"), Some("stored")])
    {
        let check = models.check_auth(id).await.unwrap();
        assert_eq!(check.and_then(|c| c.source).as_deref(), expected);
    }
    let checks = store.take_reads();
    let available = models.get_available(None).await.unwrap();
    assert_eq!(
        available
            .iter()
            .map(|m| m.provider.as_str())
            .collect::<Vec<_>>(),
        ["ambient", "oauth", "stored"]
    );
    let chat = store.take_reads();
    assert_eq!(models.get_all_available(None).await.unwrap().len(), 3);
    assert_eq!([checks, chat, store.take_reads()], [ids; 3]);
}

#[tokio::test]
async fn checks_provider_auth_without_oauth_and_filters_available_models() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::clone(&credentials));
        value
    });
    let mut ambient = TestProvider::new("ambient");
    ambient.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("env-key"))),
        oauth: None,
    };
    models.set_provider(Arc::new(ambient));
    let mut missing = TestProvider::new("missing");
    missing.auth = ProviderAuth {
        api_key: Some(env_key_auth(None)),
        oauth: None,
    };
    models.set_provider(Arc::new(missing));
    let mut oauth = TestProvider::new("oauth");
    oauth.auth = ProviderAuth {
        api_key: None,
        oauth: Some(OAuthAuth {
            name: String::from("Test OAuth"),
            is_subscription: false,
            login_label: None,
            signed_in_label: None,
            login: None,
            to_auth: Arc::new(|credential| {
                let access = ExposeSecret::expose_secret(&credential.access).to_owned();
                Box::pin(async move {
                    Ok(ModelAuth {
                        api_key: Some(secrecy::SecretString::from(access)),
                        ..ModelAuth::default()
                    })
                })
            }),
            refresh: failing_refresh(),
        }),
    };
    models.set_provider(Arc::new(oauth));
    credentials
        .modify(
            "oauth",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::OAuth(OAuthCredential {
                        access: secrecy::SecretString::from(String::from("expired")),
                        refresh: secrecy::SecretString::from(String::from("refresh")),
                        expires: 0.0,
                        extra: Map::new(),
                        key_order: Vec::new(),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("modify: {e}"));
    let ambient_check = models
        .check_auth("ambient")
        .await
        .unwrap_or_else(|e| panic!("check: {e}"));
    assert_eq!(
        ambient_check.map(|c| (c.source, c.kind.as_str())),
        Some((Some(String::from("env")), "api_key"))
    );
    assert!(
        models
            .check_auth("missing")
            .await
            .unwrap_or_else(|e| panic!("check: {e}"))
            .is_none()
    );
    let oauth_check = models
        .check_auth("oauth")
        .await
        .unwrap_or_else(|e| panic!("check: {e}"));
    assert_eq!(
        oauth_check.map(|c| (c.source, c.kind.as_str())),
        Some((Some(String::from("OAuth")), "oauth"))
    );
    let available = models
        .get_available(None)
        .await
        .unwrap_or_else(|e| panic!("available: {e}"));
    assert_eq!(
        available
            .iter()
            .map(|m| m.provider.as_str().to_owned())
            .collect::<Vec<_>>(),
        ["ambient", "oauth"]
    );
    assert_eq!(
        models
            .get_available(Some("ambient"))
            .await
            .unwrap_or_else(|e| panic!("available: {e}"))
            .iter()
            .map(|m| m.provider.as_str().to_owned())
            .collect::<Vec<_>>(),
        ["ambient"]
    );
}

struct NoopAuthInteraction;
impl ovo_ai::auth::types::AuthInteraction for NoopAuthInteraction {
    fn signal(&self) -> CancellationToken {
        CancellationToken::new()
    }
    fn prompt(
        &self,
        _prompt: ovo_ai::auth::types::AuthPrompt,
    ) -> BoxFuture<'_, Result<String, ModelsError>> {
        Box::pin(async { Err(ModelsError::new(ModelsErrorCode::Auth, "unexpected")) })
    }
    fn notify(&self, _event: ovo_ai::auth::types::AuthEvent) {}
}

#[tokio::test]
async fn runs_provider_login_and_logout_through_the_credential_store() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::clone(&credentials));
        value
    });
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(env_key_auth(None).with_login(Arc::new(|_| {
            Box::pin(async {
                Ok(ApiKeyCredential {
                    key: Some(secrecy::SecretString::from(String::from("logged-in"))),
                    env: None,
                })
            })
        }))),
        oauth: Some(OAuthAuth {
            name: String::from("Test OAuth"),
            is_subscription: false,
            login_label: None,
            signed_in_label: None,
            login: None,
            to_auth: Arc::new(|credential| {
                let access = ExposeSecret::expose_secret(&credential.access).to_owned();
                Box::pin(async move {
                    Ok(ModelAuth {
                        api_key: Some(secrecy::SecretString::from(access)),
                        ..ModelAuth::default()
                    })
                })
            }),
            refresh: failing_refresh(),
        }),
    };
    models.set_provider(Arc::new(provider));
    let credential = Credential::ApiKey(ApiKeyCredential {
        key: Some(secrecy::SecretString::from(String::from("logged-in"))),
        env: None,
    });
    let saved = models
        .login(
            "p1",
            ovo_ai::models::AuthType::ApiKey,
            Arc::new(NoopAuthInteraction),
            ovo_ai::auth::types::LoginOptions::default(),
        )
        .await
        .unwrap_or_else(|e| panic!("login: {e}"));
    assert_eq!(saved, credential);
    let stored = credentials
        .read("p1")
        .await
        .unwrap_or_else(|e| panic!("read: {e}"));
    assert_eq!(stored, Some(credential));
    models
        .logout("p1", None)
        .await
        .unwrap_or_else(|e| panic!("logout: {e}"));
    assert!(
        credentials
            .read("p1")
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .is_none()
    );
}

#[tokio::test]
async fn a_stored_credential_without_a_matching_handler_blocks_ambient_fallback() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::clone(&credentials));
        value
    });
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("env-key"))),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    credentials
        .modify(
            "p1",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::OAuth(OAuthCredential {
                        access: secrecy::SecretString::from(String::from("a")),
                        refresh: secrecy::SecretString::from(String::from("r")),
                        expires: 0.0,
                        extra: Map::new(),
                        key_order: Vec::new(),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("modify: {e}"));
    let resolution = models
        .get_auth(
            ProviderOrModel::Id("p1"),
            &AuthResolutionOverrides::default(),
        )
        .await;
    // Upstream resolves `undefined`; the Rust overlay surfaces the M5
    // OAuth gap as `Err` — either way the ambient env key is not used.
    match resolution {
        Ok(r) => assert!(r.is_none()),
        Err(e) => assert_eq!(e.code, ModelsErrorCode::Oauth),
    }
}

/// A `CredentialStore` whose `read` always fails.
struct FailingStore;

impl CredentialStore for FailingStore {
    fn read<'a>(
        &'a self,
        _id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async { Err(AuthError::models(ModelsErrorCode::Auth, "disk on fire")) })
    }
    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async { Ok(Vec::new()) })
    }
    fn mutate<'a>(
        &'a self,
        _id: &'a str,
        _f: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async { Err(AuthError::models(ModelsErrorCode::Auth, "disk on fire")) })
    }
    fn delete<'a>(
        &'a self,
        _id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn wraps_credential_store_failures_in_models_error() {
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::new(FailingStore));
        value
    });
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("env-key"))),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    let error = models
        .get_auth(
            ProviderOrModel::Id("p1"),
            &AuthResolutionOverrides::default(),
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_eq!(error.code, ModelsErrorCode::Auth);
}

#[tokio::test]
async fn wraps_api_key_auth_failures_in_models_error() {
    let models = models();
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Failing",
            Arc::new(|_| Box::pin(async { Err(String::from("nope")) })),
        )),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    let error = models
        .get_auth(
            ProviderOrModel::Id("p1"),
            &AuthResolutionOverrides::default(),
        )
        .await
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_eq!(error.code, ModelsErrorCode::Auth);
}

/// parity: AI-FAUX
// Folded from `models_faux.rs` — ovo-specific registry/stream
// coverage that has no upstream `it` of its own.
fn seeded_models() -> (Arc<Models>, ovo_testkit::faux::FauxProvider) {
    let models = create_models(CreateModelsOptions::default());
    let faux =
        faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux provider: {e}"));
    models.set_provider(Arc::clone(&faux.provider));
    models.set_provider(Arc::clone(&faux.provider));
    (models, faux)
}

fn text_context(text: &str) -> Context {
    serde_json::from_value(json!({
        "messages": [{"role": "user", "content": text, "timestamp": 0}],
    }))
    .unwrap_or_else(|error| panic!("context: {error}"))
}

#[test]
fn registry_lookups_and_filters() {
    let (models, faux) = seeded_models();
    assert_eq!(models.get_providers().len(), 1);
    assert_eq!(models.get_models(None).len(), 1);
    let model = models
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("model not found"));
    assert_eq!(model.api.as_str(), "faux");
    assert!(has_api(&AnyModel::Chat(Box::new(model.clone())), "faux"));
    assert!(models_are_equal(
        &AnyModel::Chat(Box::new(model)),
        &AnyModel::Chat(Box::new(faux.models()[0].clone())),
    ));
    let levels = get_supported_thinking_levels(&faux.models()[0]);
    assert_eq!(levels, [ModelThinkingLevel::Off]);
    assert_eq!(
        clamp_thinking_level(&faux.models()[0], ModelThinkingLevel::High),
        ModelThinkingLevel::Off
    );
}

#[test]
fn merge_headers_case_insensitive() {
    let mut base = Map::new();
    base.insert(String::from("Authorization"), json!("a"));
    let mut override_ = Map::new();
    override_.insert(String::from("authorization"), json!("b"));
    let merged = merge_headers(Some(&base), Some(&override_)).expect("merged");
    assert_eq!(merged.len(), 1);
    assert_eq!(
        merged.get("authorization").and_then(|v| v.as_str()),
        Some("b")
    );
}

/// models.ts `mergeHeaders` deletes the replaced key (`delete merged[k]`),
/// so the other headers keep their order and the override goes last.
#[test]
fn merge_headers_keeps_order_of_the_rest() {
    let base: Map<String, Value> = ["a", "b", "c", "d"]
        .iter()
        .map(|name| ((*name).to_owned(), json!(name)))
        .collect();
    let mut override_ = Map::new();
    override_.insert(String::from("A"), json!("x"));
    let merged = merge_headers(Some(&base), Some(&override_)).expect("merged");
    let names: Vec<&str> = merged.keys().map(String::as_str).collect();
    assert_eq!(names, ["b", "c", "d", "A"], "header order");
}

#[tokio::test]
async fn stream_queued_response() {
    let (models, faux) = seeded_models();
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("hello")]),
    ))]);
    let model = models
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("model not found"));
    let context = text_context("hi");
    let result = models.complete(&model, &context, None).await;
    assert_eq!(result.stop_reason, StopReason::Stop);
    let text = result
        .content
        .iter()
        .find_map(|b| match b {
            ovo_ai::types::content::AssistantContentBlock::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .expect("text");
    assert_eq!(text, "hello");
    assert_eq!(
        faux.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .call_count,
        1
    );
}

#[tokio::test]
async fn stream_empty_queue_errors() {
    let (models, _faux) = seeded_models();
    let model = models
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("model not found"));
    let context = text_context("hi");
    let result = models.complete(&model, &context, None).await;
    assert_eq!(result.stop_reason, StopReason::Error);
}

#[tokio::test]
async fn refresh_static_provider_no_op() {
    let (models, _faux) = seeded_models();
    let result = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(!result.aborted);
    assert!(result.errors.is_empty());
}

async fn store_api_key_account(
    credentials: &Arc<InMemoryCredentialStore>,
    provider_id: &'static str,
    account: &str,
    key: &str,
) {
    let account = account.to_owned();
    let key = key.to_owned();
    credentials
        .modify(
            provider_id,
            Box::new(move |_| {
                Box::pin(async move {
                    Ok(Some(Credential::ApiKey(ApiKeyCredential {
                        key: Some(secrecy::SecretString::from(key)),
                        env: Some(
                            json!({"ACCOUNT_ID": account})
                                .as_object()
                                .cloned()
                                .unwrap_or_default(),
                        ),
                    })))
                })
            }),
        )
        .await
        .unwrap_or_else(|error| panic!("store credential: {error}"));
}

/// Poll a response through its two scripted pending fetches and count each
/// stream's terminal events, proving the pending state emits one terminal.
async fn pending_terminal_counts(
    models: &Arc<Models>,
    model: &Model,
    handle: &DeferredHandle,
) -> Vec<usize> {
    let mut terminal_counts = Vec::new();
    for _ in 0..2 {
        let mut stream = models.stream_deferred(
            model,
            handle,
            Some(DeferredFetchOptions {
                base: RequestOptions::default(),
                wait: Some(0),
            }),
        );
        let mut terminals = 0usize;
        while let Some(event) = stream.next().await {
            if matches!(
                event,
                ovo_ai::stream::AssistantMessageEvent::Done { .. }
                    | ovo_ai::stream::AssistantMessageEvent::Error { .. }
            ) {
                terminals += 1;
            }
        }
        terminal_counts.push(terminals);
        let pending = stream.result().await;
        assert_eq!(pending.stop_reason, StopReason::Deferred, "{pending:?}");
        assert_eq!(
            pending.deferred.as_ref(),
            Some(handle),
            "pending fetch retains the durable handle"
        );
    }
    terminal_counts
}

/// A handle whose id is absent, or whose routing fields do not match the
/// stored id, is pi's unknown-response error rather than a cancelled one.
async fn assert_unknown_deferred_fetch(
    models: &Arc<Models>,
    model: &Model,
    handle: &DeferredHandle,
) {
    let unknown = models.fetch_deferred(model, handle, None).await;
    assert_eq!(unknown.stop_reason, StopReason::Error, "{unknown:?}");
    assert_eq!(
        unknown.error_message.as_deref(),
        Some(format!("Unknown faux deferred response: {}", handle.id).as_str()),
        "unknown and mismatched handles stay distinct from cancellation"
    );
}

/// Empty and provider/model/api-mismatched handles are all the same
/// unknown-response failure, distinct from cancellation.
async fn assert_unknown_and_mismatched_deferred_fetches(
    models: &Arc<Models>,
    model: &Model,
    handle: &DeferredHandle,
) {
    assert_unknown_deferred_fetch(
        models,
        model,
        &DeferredHandle::new("faux", "faux-1", "faux", ""),
    )
    .await;
    for field in ["provider", "model", "api"] {
        let mut mismatched = handle.clone();
        match field {
            "provider" => "other-provider".clone_into(&mut mismatched.provider),
            "model" => "other-model".clone_into(&mut mismatched.model_id),
            _ => "other-api".clone_into(&mut mismatched.api),
        }
        assert_unknown_deferred_fetch(models, model, &mismatched).await;
    }
}

/// parity: AI-DEFERRED
///
/// `AI-DEFERRED` — option-triggered submission, pending polls, one
/// cached resolution, repeated cancellation and the cancelled terminal.
#[tokio::test]
async fn deferred_lifecycle() {
    let faux = faux_provider(FauxOptions {
        deferred: Some(FauxDeferredOptions {
            pending_fetches: 2,
            poll_after_ms: Some(25),
        }),
        ..FauxOptions::default()
    })
    .unwrap_or_else(|e| panic!("faux provider: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    faux.set_responses(vec![
        FauxResponseStep::Factory(Box::new(|_context, _options, _state, _model| {
            Box::pin(async move {
                // The first fetch's duration includes resolution time; an
                // independently timed repeat could not equal it exactly.
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                Ok(faux_assistant_message(vec![faux_text("ready")]))
            })
        })),
        FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text(
            "cancelled",
        )]))),
    ]);
    let model = models
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("model"));
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Options {
        window: Some(DeferredWindow::Hours24),
    });
    let submitted = models
        .stream_simple(&model, &text_context("hi"), Some(submit))
        .result()
        .await;
    assert_eq!(submitted.stop_reason, StopReason::Deferred, "{submitted:?}");
    assert_eq!(
        submitted.content,
        Vec::new(),
        "submission emits no response blocks"
    );
    let handle = submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submission handle"));
    assert_eq!(handle.poll_after_ms, Some(25));

    let terminal_counts = pending_terminal_counts(&models, &model, &handle).await;
    assert_eq!(
        terminal_counts,
        vec![1, 1],
        "one terminal per pending fetch"
    );

    let first = models
        .fetch_deferred(
            &model,
            &handle,
            Some(DeferredFetchOptions {
                base: RequestOptions::default(),
                wait: Some(0),
            }),
        )
        .await;
    assert_eq!(first.stop_reason, StopReason::Stop, "{first:?}");
    assert!(
        first.duration_ms.is_some(),
        "the resolution-time timestamp lets the first terminal write durationMs"
    );
    let second = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(
        second, first,
        "the completed response is cached stably, including the first terminal's durationMs"
    );
    assert_eq!(
        faux.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .deferred_fetch_count,
        4
    );

    assert_unknown_and_mismatched_deferred_fetches(&models, &model, &handle).await;

    let mut submit_cancel = SimpleStreamOptions::default();
    submit_cancel.deferred = Some(DeferredRequest::Enabled(true));
    let cancelled_submission = models
        .stream_simple(&model, &text_context("hi"), Some(submit_cancel))
        .result()
        .await;
    let cancelled_handle = cancelled_submission
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("cancelled submission handle"));
    for _ in 0..2 {
        models
            .cancel_deferred(&model, &cancelled_handle, None)
            .await
            .unwrap_or_else(|error| panic!("cancel: {error}"));
    }
    assert_eq!(
        faux.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancelled_deferred,
        vec![cancelled_handle.clone(), cancelled_handle.clone()]
    );
    let cancelled = models.fetch_deferred(&model, &cancelled_handle, None).await;
    assert_eq!(cancelled.stop_reason, StopReason::Error, "{cancelled:?}");
    assert_eq!(
        cancelled.error_message.as_deref(),
        Some(
            format!(
                "Faux deferred response was cancelled: {}",
                cancelled_handle.id
            )
            .as_str()
        )
    );
}

/// Deferred resolution reuses the submission context/options except pi's
/// three submission-only fields: `deferred`, its signal and its response hook.
#[tokio::test]
async fn deferred_resolution_strips_submission_only_options() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let observed = Arc::new(Mutex::new(Vec::<(bool, bool, bool, bool)>::new()));
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new({
        let observed = Arc::clone(&observed);
        move |context, options, _state, model| {
            let observed = Arc::clone(&observed);
            let observation = (
                context.messages().is_empty(),
                options.deferred.is_some(),
                options.base.signal.is_some(),
                options.base.on_response.is_some(),
            );
            let model_id = model.id.clone();
            Box::pin(async move {
                observed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(observation);
                assert_eq!(model_id, "faux-1", "submission model");
                Ok(faux_assistant_message(vec![faux_text("stripped")]))
            })
        }
    }))]);
    let response_calls = Arc::new(Mutex::new(0usize));
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Enabled(true));
    submit.base.signal = Some(CancellationToken::new());
    submit.base.on_response = Some({
        let response_calls = Arc::clone(&response_calls);
        Arc::new(move |_metadata, _model| {
            let response_calls = Arc::clone(&response_calls);
            Box::pin(async move {
                *response_calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
            })
        })
    });
    let model = faux.get_model().clone();
    let submitted = models
        .stream_simple(&model, &text_context("hi"), Some(submit))
        .result()
        .await;
    let handle = submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submission handle"));
    assert_eq!(
        *response_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        1,
        "submission invokes its response hook once"
    );

    let fetched = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(fetched.stop_reason, StopReason::Stop, "{fetched:?}");
    assert_eq!(
        observed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        &[(false, false, false, false)],
        "context/model stay intact while deferred, signal and onResponse are stripped"
    );
    assert_eq!(
        *response_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        1,
        "resolution does not invoke the submission response hook again"
    );
}

/// A fetch dropped while its scripted response is resolving cannot cancel
/// pi's shared resolution promise; a concurrent fetch uses that same resolution.
#[tokio::test(flavor = "current_thread")]
async fn deferred_dropped_fetch_does_not_replay_resolution() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let executions = Arc::new(Mutex::new(0usize));
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new({
        let executions = Arc::clone(&executions);
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        move |_context, _options, _state, _model| {
            let executions = Arc::clone(&executions);
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            Box::pin(async move {
                *executions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                started.notify_one();
                release.notified().await;
                Ok(faux_assistant_message(vec![faux_text("resolved once")]))
            })
        }
    }))]);
    let model = faux.get_model();
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Enabled(true));
    let submitted = models
        .stream_simple(model, &text_context("hi"), Some(submit))
        .result()
        .await;
    let handle = submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submission handle"));

    let first = models.stream_deferred(model, &handle, None);
    let first_task = tokio::spawn(async move { first.result().await });
    let second_models = Arc::clone(&models);
    let second_model = model.clone();
    let second_handle = handle.clone();
    let second_task = tokio::spawn(async move {
        second_models
            .fetch_deferred(&second_model, &second_handle, None)
            .await
    });
    started.notified().await;
    first_task.abort();
    let joined = first_task.await;
    assert!(
        joined.is_err_and(|error| error.is_cancelled()),
        "the gated first fetch cannot finish before its release"
    );
    release.notify_one();

    let second = second_task
        .await
        .unwrap_or_else(|error| panic!("second fetch task: {error}"));
    assert_eq!(second.stop_reason, StopReason::Stop, "{second:?}");
    assert_eq!(
        *executions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        1,
        "dropping the first fetch must not replay the scripted response"
    );
}

/// Cancelling a fetch's signal while its scripted response resolves does not
/// cancel pi's shared resolution promise; later fetches reuse that one result.
#[tokio::test(flavor = "current_thread")]
async fn deferred_aborted_fetch_does_not_replay_resolution() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let executions = Arc::new(Mutex::new(0usize));
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    faux.set_responses(vec![FauxResponseStep::Factory(Box::new({
        let executions = Arc::clone(&executions);
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        move |_context, _options, _state, _model| {
            let executions = Arc::clone(&executions);
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            Box::pin(async move {
                *executions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                started.notify_one();
                release.notified().await;
                Ok(faux_assistant_message(vec![faux_text("aborted once")]))
            })
        }
    }))]);
    let model = faux.get_model();
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Enabled(true));
    let submitted = models
        .stream_simple(model, &text_context("hi"), Some(submit))
        .result()
        .await;
    let handle = submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submission handle"));

    let signal = CancellationToken::new();
    let mut fetch_options = DeferredFetchOptions::default();
    fetch_options.base.signal = Some(signal.clone());
    let first = models.stream_deferred(model, &handle, Some(fetch_options));
    let first_task = tokio::spawn(async move { first.result().await });
    started.notified().await;
    signal.cancel();
    release.notify_one();
    let aborted = first_task
        .await
        .unwrap_or_else(|error| panic!("aborted fetch task: {error}"));
    assert_eq!(aborted.stop_reason, StopReason::Aborted, "{aborted:?}");
    assert_eq!(
        aborted.error_message.as_deref(),
        Some("Request was aborted")
    );

    let first_retry = models.fetch_deferred(model, &handle, None).await;
    let second_retry = models.fetch_deferred(model, &handle, None).await;
    assert_eq!(first_retry.stop_reason, StopReason::Stop, "{first_retry:?}");
    assert_eq!(second_retry, first_retry, "cached after the aborted fetch");
    assert_eq!(
        *executions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        1,
        "aborting the fetch must not replay the scripted response"
    );
}

fn recording_chat_api(recorder: &Arc<RecordingDeferredApi>) -> Arc<dyn ChatApi> {
    Arc::<RecordingDeferredApi>::clone(recorder)
}

/// Account-aware API-key auth used to prove each deferred operation
/// re-resolves the credential current at that operation.
fn deferred_account_auth() -> ApiKeyAuth {
    ApiKeyAuth::custom(
        "Deferred account",
        Arc::new(|input| {
            let key = input
                .credential
                .and_then(|credential| credential.key.as_ref())
                .map(|key| ExposeSecret::expose_secret(key).to_owned());
            let account = input
                .credential
                .and_then(|credential| credential.env.as_ref())
                .and_then(|env| env.get("ACCOUNT_ID"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            Box::pin(async move {
                Ok(key.zip(account).map(|(key, account)| AuthResult {
                    auth: ModelAuth {
                        api_key: Some(secrecy::SecretString::from(key)),
                        headers: Some(
                            json!({"x-auth-account": account, "x-shared": "auth"})
                                .as_object()
                                .cloned()
                                .unwrap_or_default(),
                        ),
                        base_url: Some(format!("https://deferred.test/{account}")),
                    },
                    env: Some(
                        json!({"RESOLVED_ACCOUNT": account})
                            .as_object()
                            .cloned()
                            .unwrap_or_default(),
                    ),
                    source: None,
                }))
            })
        }),
    )
}

/// Registry, account store and recording API for the authenticated
/// deferred forwarding test.
struct DeferredAuthFixture {
    credentials: Arc<InMemoryCredentialStore>,
    models: Arc<Models>,
    model: Model,
    recorder: Arc<RecordingDeferredApi>,
    response_calls: Arc<Mutex<Vec<(u16, String)>>>,
    signal: CancellationToken,
}

impl DeferredAuthFixture {
    async fn new(provider: &'static str) -> Self {
        let credentials = Arc::new(InMemoryCredentialStore::new());
        let store: Arc<dyn CredentialStore> = Arc::<InMemoryCredentialStore>::clone(&credentials);
        let mut create = CreateModelsOptions::default();
        create.credentials = Some(store);
        create.identity = Some(ClientIdentity {
            version: Some(String::from("registry-version")),
            ..ClientIdentity::default()
        });
        let models = create_models(create);
        let recorder = Arc::new(RecordingDeferredApi::new());
        let mut model = test_model(provider, "deferred-model");
        model.headers = Some(
            json!({"x-model": "model", "x-shared": "model"})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        let provider_impl = create_provider(ProviderSpec {
            id: provider.to_owned(),
            name: None,
            base_url: None,
            headers: None,
            auth: ProviderAuth {
                api_key: Some(deferred_account_auth()),
                oauth: None,
            },
            models: vec![AnyModel::Chat(Box::new(model.clone()))],
            api: Some(ApiDispatch::Single(recording_chat_api(&recorder))),
            images: std::collections::BTreeMap::new(),
            classifiers: std::collections::BTreeMap::new(),
            fetch_models: None,
            filter_models: None,
            filter_all_models: None,
        })
        .unwrap_or_else(|error| panic!("provider: {error}"));
        models.set_provider(Arc::new(provider_impl));
        store_api_key_account(&credentials, provider, "first", "first-key").await;
        Self {
            credentials,
            models,
            model,
            recorder,
            response_calls: Arc::new(Mutex::new(Vec::new())),
            signal: CancellationToken::new(),
        }
    }

    fn request_options(&self) -> RequestOptions {
        let mut base = RequestOptions::default();
        base.headers = Some(
            json!({"x-request": "request", "x-shared": "request"})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        base.env = Some(
            json!({"REQUEST_ENV": "request"})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        base.identity = Some(ClientIdentity {
            version: Some(String::from("request-version")),
            ..ClientIdentity::default()
        });
        base.session_id = Some(String::from("session-1"));
        base.signal = Some(self.signal.clone());
        base.transform_headers = Some(Arc::new(|mut headers| {
            Box::pin(async move {
                headers.insert(String::from("x-transformed"), json!("transformed"));
                Ok(headers)
            })
        }));
        base.on_response = Some(recorded_response_hook(&self.response_calls));
        base
    }
}

/// Assert the first fetch received the authenticated model and every
/// request-side field after the same merge order as normal streaming.
fn assert_forwarded_fetch(call: &(Model, DeferredFetchOptions), signal: &CancellationToken) {
    let (request_model, options) = call;
    assert_eq!(
        request_model.base_url, "https://deferred.test/first",
        "authenticated model base URL"
    );
    assert_eq!(
        options
            .base
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("first-key"),
        "resolved account key"
    );
    let headers = options
        .base
        .headers
        .as_ref()
        .unwrap_or_else(|| panic!("merged headers"));
    assert_eq!(
        headers.get("x-auth-account"),
        Some(&json!("first")),
        "auth header"
    );
    assert_eq!(
        headers.get("x-model"),
        Some(&json!("model")),
        "model header"
    );
    assert_eq!(
        headers.get("x-request"),
        Some(&json!("request")),
        "request header"
    );
    assert_eq!(
        headers.get("x-transformed"),
        Some(&json!("transformed")),
        "transformed header"
    );
    assert_eq!(
        headers.get("x-shared"),
        Some(&json!("request")),
        "request headers win over auth and model headers"
    );
    let env = options
        .base
        .env
        .as_ref()
        .unwrap_or_else(|| panic!("merged env"));
    assert_eq!(
        env.get("RESOLVED_ACCOUNT"),
        Some(&json!("first")),
        "auth env"
    );
    assert_eq!(
        env.get("REQUEST_ENV"),
        Some(&json!("request")),
        "request env"
    );
    assert_eq!(
        options
            .base
            .identity
            .as_ref()
            .and_then(|identity| identity.version.as_deref()),
        Some("request-version"),
        "request identity overrides registry identity"
    );
    assert_eq!(
        options.base.session_id.as_deref(),
        Some("session-1"),
        "session id"
    );
    assert_eq!(options.wait, Some(7), "fetch wait");
    assert!(
        options.base.transform_headers.is_none(),
        "transformHeaders is applied once and then removed"
    );
    assert!(
        options
            .base
            .signal
            .as_ref()
            .is_some_and(|token| !token.is_cancelled()),
        "the same live signal token is forwarded"
    );
    signal.cancel();
    assert!(
        options
            .base
            .signal
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled),
        "cancelling the caller token is visible through the forwarded clone"
    );
    let debug = format!("{options:?}");
    assert!(!debug.contains("first-key"), "{debug}");
    assert!(debug.contains("<redacted>"), "{debug}");
}

/// Deferred requests receive the fully authenticated request model and
/// options, and every operation resolves the current credential again.
#[tokio::test]
async fn deferred_requests_forward_authenticated_options_and_reresolve_accounts() {
    const PROVIDER: &str = "deferred-auth";
    let fixture = DeferredAuthFixture::new(PROVIDER).await;
    let handle = DeferredHandle::new(PROVIDER, "deferred-model", "test-api", "response-1");
    let fetched = fixture
        .models
        .fetch_deferred(
            &fixture.model,
            &handle,
            Some(DeferredFetchOptions {
                base: fixture.request_options(),
                wait: Some(7),
            }),
        )
        .await;
    assert_eq!(fetched.stop_reason, StopReason::Stop, "{fetched:?}");

    let fetch_calls = fixture.recorder.fetch_calls.lock().unwrap().clone();
    assert_eq!(fetch_calls.len(), 1);
    assert_forwarded_fetch(&fetch_calls[0], &fixture.signal);
    assert_eq!(
        fixture.response_calls.lock().unwrap().as_slice(),
        &[(200, String::from("https://deferred.test/first"))]
    );

    let mut cancel_options = RequestOptions::default();
    cancel_options.on_response = Some(recorded_response_hook(&fixture.response_calls));
    fixture
        .models
        .cancel_deferred(&fixture.model, &handle, Some(cancel_options))
        .await
        .unwrap_or_else(|error| panic!("cancel: {error}"));
    let cancel_calls = fixture.recorder.cancel_calls.lock().unwrap().clone();
    assert_eq!(cancel_calls.len(), 1);
    assert_eq!(cancel_calls[0].0.base_url, "https://deferred.test/first");
    assert_eq!(
        cancel_calls[0]
            .1
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("first-key")
    );

    store_api_key_account(&fixture.credentials, PROVIDER, "second", "second-key").await;
    let refetched = fixture
        .models
        .fetch_deferred(&fixture.model, &handle, None)
        .await;
    assert_eq!(refetched.stop_reason, StopReason::Stop, "{refetched:?}");
    let refetch_calls = fixture.recorder.fetch_calls.lock().unwrap().clone();
    assert_eq!(refetch_calls.len(), 2);
    assert_eq!(refetch_calls[1].0.base_url, "https://deferred.test/second");
    assert_eq!(
        refetch_calls[1]
            .1
            .base
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("second-key")
    );
    fixture
        .models
        .cancel_deferred(&fixture.model, &handle, None)
        .await
        .unwrap_or_else(|error| panic!("second cancel: {error}"));
    let second_cancel_calls = fixture.recorder.cancel_calls.lock().unwrap().clone();
    assert_eq!(second_cancel_calls.len(), 2);
    assert_eq!(
        second_cancel_calls[1].0.base_url, "https://deferred.test/second",
        "cancellation re-resolves the current account"
    );
    assert_eq!(
        second_cancel_calls[1]
            .1
            .api_key
            .as_ref()
            .map(ExposeSecret::expose_secret),
        Some("second-key")
    );
    assert_eq!(
        fixture.response_calls.lock().unwrap().len(),
        2,
        "the fetch and cancel hooks that were supplied each report a response"
    );
}

fn recorded_response_hook(
    response_calls: &Arc<Mutex<Vec<(u16, String)>>>,
) -> ovo_ai::options::OnResponse {
    let response_calls = Arc::clone(response_calls);
    Arc::new(move |metadata, model| {
        let response_calls = Arc::clone(&response_calls);
        let status = metadata.status;
        let base_url = model.base_url.clone();
        Box::pin(async move {
            response_calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((status, base_url));
        })
    })
}

/// Unknown and incapable providers fail before auth resolution, with
/// pi's exact stream and typed-cancel shapes.
#[tokio::test]
async fn deferred_capability_errors_precede_auth() {
    let models = models();
    let resolver_calls = Arc::new(Mutex::new(0usize));
    let mut provider = TestProvider::new("plain");
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Counted",
            Arc::new({
                let resolver_calls = Arc::clone(&resolver_calls);
                move |_| {
                    let resolver_calls = Arc::clone(&resolver_calls);
                    Box::pin(async move {
                        *resolver_calls.lock().unwrap() += 1;
                        Ok(None)
                    })
                }
            }),
        )),
        oauth: None,
    };
    provider.set(&models);
    let model = test_model("plain", "model-a");
    let missing_model = test_model("missing", "model-a");
    let handle = DeferredHandle::new("plain", "model-a", "test-api", "response-1");

    let missing_fetch = models.fetch_deferred(&missing_model, &handle, None).await;
    assert_eq!(missing_fetch.stop_reason, StopReason::Error);
    assert_eq!(
        missing_fetch.error_message.as_deref(),
        Some("Unknown provider: missing")
    );
    let missing_cancel = models
        .cancel_deferred(&missing_model, &handle, None)
        .await
        .unwrap_err();
    assert_eq!(missing_cancel.code, ModelsErrorCode::Provider);
    assert_eq!(missing_cancel.to_string(), "Unknown provider: missing");

    let unsupported_fetch = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(unsupported_fetch.stop_reason, StopReason::Error);
    assert_eq!(
        unsupported_fetch.error_message.as_deref(),
        Some("Provider plain does not support deferred responses")
    );
    let unsupported_cancel = models
        .cancel_deferred(&model, &handle, None)
        .await
        .unwrap_err();
    assert_eq!(unsupported_cancel.code, ModelsErrorCode::Provider);
    assert_eq!(
        unsupported_cancel.to_string(),
        "Provider plain does not support deferred responses"
    );
    assert_eq!(
        *resolver_calls.lock().unwrap(),
        0,
        "capability is checked before auth"
    );
}

/// A capable provider still uses the ordinary auth/abort dispatch path:
/// fetch reports the setup failure in-band and cancel returns it typed.
#[tokio::test]
async fn deferred_auth_and_abort_errors_use_ordinary_dispatch_paths() {
    const PROVIDER: &str = "deferred-unconfigured";
    let models = models();
    let late = faux_provider(FauxOptions::default()).expect("late provider");
    let missing = DeferredHandle::new("faux", "faux-1", "faux", "missing");
    let mut stream = models.stream_deferred(late.get_model(), &missing, None);
    models.set_provider(Arc::clone(&late.provider));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        assert!(matches!(
            stream.next().await,
            Some(ovo_ai::stream::AssistantMessageEvent::Error { .. })
        ));
        assert!(stream.next().await.is_none());
        let error = stream.result().await;
        assert_eq!(error.stop_reason, StopReason::Error);
        assert_eq!(
            error.error_message.as_deref(),
            Some("Unknown provider: faux")
        );
        assert_eq!(late.state.lock().unwrap().deferred_fetch_count, 0);
    })
    .await
    .expect("missing provider terminal");

    let recorder = Arc::new(RecordingDeferredApi::new());
    let model = test_model(PROVIDER, "model-a");
    let provider = create_provider(ProviderSpec {
        id: PROVIDER.to_owned(),
        name: None,
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(env_key_auth(None)),
            oauth: None,
        },
        models: vec![AnyModel::Chat(Box::new(model.clone()))],
        api: Some(ApiDispatch::Single(recording_chat_api(&recorder))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
    .unwrap_or_else(|error| panic!("provider: {error}"));
    models.set_provider(Arc::new(provider));
    let handle = DeferredHandle::new(PROVIDER, "model-a", "test-api", "response-1");

    let unconfigured = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(
        unconfigured.stop_reason,
        StopReason::Error,
        "{unconfigured:?}"
    );
    assert_eq!(
        unconfigured.error_message.as_deref(),
        Some(format!("Provider is not configured: {PROVIDER}").as_str())
    );
    let unconfigured_cancel = models
        .cancel_deferred(&model, &handle, None)
        .await
        .unwrap_err();
    assert_eq!(unconfigured_cancel.code, ModelsErrorCode::Auth);
    assert_eq!(
        unconfigured_cancel.to_string(),
        format!("Provider is not configured: {PROVIDER}")
    );

    let signal = CancellationToken::new();
    signal.cancel();
    let mut fetch_options = DeferredFetchOptions::default();
    fetch_options.base.signal = Some(signal.clone());
    let aborted = models
        .fetch_deferred(&model, &handle, Some(fetch_options))
        .await;
    assert_eq!(aborted.stop_reason, StopReason::Aborted, "{aborted:?}");
    assert_eq!(
        aborted.error_message.as_deref(),
        Some("This operation was aborted")
    );
    let mut cancel_options = RequestOptions::default();
    cancel_options.signal = Some(signal);
    let aborted_cancel = models
        .cancel_deferred(&model, &handle, Some(cancel_options))
        .await
        .unwrap_err();
    assert_eq!(aborted_cancel.code, ModelsErrorCode::Auth);
    assert_eq!(aborted_cancel.to_string(), "This operation was aborted");
    assert!(
        recorder.fetch_calls.lock().unwrap().is_empty()
            && recorder.cancel_calls.lock().unwrap().is_empty(),
        "auth/abort setup failures happen before provider dispatch"
    );
}

/// `createProvider` capability detection is any-API, while dispatch keeps
/// pi's per-API error for a missing or incapable implementation.
#[tokio::test]
async fn deferred_by_api_capability_detection_and_per_api_errors() {
    const PROVIDER: &str = "by-api";
    let models = models();
    let recorder = Arc::new(RecordingDeferredApi::new());
    let mut apis = std::collections::BTreeMap::new();
    let supported_api = recording_chat_api(&recorder);
    let plain_api: Arc<dyn ChatApi> = Arc::new(NoopChat);
    apis.insert(String::from("supported-api"), supported_api);
    apis.insert(String::from("plain-api"), plain_api);
    let mut supported = test_model(PROVIDER, "supported");
    supported.api = "supported-api".into();
    let mut plain = test_model(PROVIDER, "plain");
    plain.api = "plain-api".into();
    let mut missing = test_model(PROVIDER, "missing");
    missing.api = "missing-api".into();
    let provider = create_provider(ProviderSpec {
        id: PROVIDER.to_owned(),
        name: None,
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(env_key_auth(Some("ambient-key"))),
            oauth: None,
        },
        models: vec![
            AnyModel::Chat(Box::new(supported.clone())),
            AnyModel::Chat(Box::new(plain.clone())),
            AnyModel::Chat(Box::new(missing.clone())),
        ],
        api: Some(ApiDispatch::ByApi(apis)),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
    .unwrap_or_else(|error| panic!("provider: {error}"));
    assert!(provider.supports_fetch_deferred());
    assert!(provider.supports_cancel_deferred());
    models.set_provider(Arc::new(provider));
    let handle = DeferredHandle::new(PROVIDER, "supported", "supported-api", "response-1");

    let fetched = models.fetch_deferred(&supported, &handle, None).await;
    assert_eq!(fetched.stop_reason, StopReason::Stop, "{fetched:?}");
    assert_eq!(recorder.fetch_calls.lock().unwrap().len(), 1);

    for (model, api) in [(&plain, "plain-api"), (&missing, "missing-api")] {
        let per_api_fetched = models.fetch_deferred(model, &handle, None).await;
        assert_eq!(
            per_api_fetched.stop_reason,
            StopReason::Error,
            "{per_api_fetched:?}"
        );
        assert_eq!(
            per_api_fetched.error_message.as_deref(),
            Some(
                format!("Provider {PROVIDER} does not support deferred responses for \"{api}\"")
                    .as_str()
            )
        );
        let cancelled = models
            .cancel_deferred(model, &handle, None)
            .await
            .unwrap_err();
        assert_eq!(cancelled.code, ModelsErrorCode::Provider);
        assert_eq!(
            cancelled.to_string(),
            format!("Provider {PROVIDER} cannot cancel deferred responses for \"{api}\"")
        );
    }
    assert_eq!(recorder.fetch_calls.lock().unwrap().len(), 1);
    assert!(recorder.cancel_calls.lock().unwrap().is_empty());
}

async fn submit_to_provider(
    models: &Arc<Models>,
    faux: &ovo_testkit::faux::FauxProvider,
    text: &str,
) -> DeferredHandle {
    models.set_provider(Arc::clone(&faux.provider));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text(text)]),
    ))]);
    let mut options = SimpleStreamOptions::default();
    options.deferred = Some(DeferredRequest::Enabled(true));
    models
        .complete_simple(faux.get_model(), &text_context("hi"), Some(options))
        .await
        .deferred
        .unwrap_or_else(|| panic!("missing handle for {text}"))
}

async fn check_deferred_selection(replacement_answer: Option<&str>) {
    let models = models();
    let [first, second] = std::array::from_fn(|_| {
        faux_provider(FauxOptions {
            deferred_id_source: Some(FauxDeferredIdSource::new(|| "shared".to_owned())),
            ..FauxOptions::default()
        })
        .unwrap_or_else(|error| panic!("faux provider: {error}"))
    });
    let model = first.get_model();
    let handle = submit_to_provider(&models, &first, "first").await;
    if let Some(answer) = replacement_answer {
        assert_eq!(
            submit_to_provider(&models, &second, answer).await,
            handle,
            "the replacement must own an identical handle"
        );
        models.set_provider(Arc::clone(&first.provider));
    }
    let counts = || {
        [&first, &second].map(|faux| {
            faux.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .deferred_fetch_count
        })
    };
    let stream = models.stream_deferred(model, &handle, None);
    models.set_provider(Arc::clone(&second.provider));
    let result = stream.result().await;
    assert_eq!(result.stop_reason, StopReason::Stop, "{result:?}");
    assert_eq!(
        result.content,
        vec![faux_text("first")],
        "stream belongs to the original provider"
    );
    assert_eq!(
        counts(),
        [1, 0],
        "only the original provider serves the stream"
    );

    if let Some(answer) = replacement_answer {
        let next = models.fetch_deferred(model, &handle, None).await;
        assert_eq!(next.stop_reason, StopReason::Stop, "{next:?}");
        assert_eq!(
            next.content,
            vec![faux_text(answer)],
            "the next call selects the replacement"
        );
    } else {
        assert_unknown_deferred_fetch(&models, model, &handle).await;
    }
    assert_eq!(
        counts(),
        [1, 1],
        "only the replacement serves the next fetch"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn deferred_dispatch_keeps_the_provider_that_resolved_auth() {
    for answer in [None, Some("second")] {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            check_deferred_selection(answer),
        )
        .await
        .expect("deferred provider selection");
    }
    let models = models();
    let model = test_model("replaced", "model-a");
    let handle = DeferredHandle::new("replaced", "model-a", "test-api", "response-1");
    let second = Arc::new(RecordingDeferredApi::new());
    let auth = |name: &'static str| {
        ApiKeyAuth::custom(
            "snapshot",
            Arc::new(move |_| {
                Box::pin(async move {
                    Ok(Some(AuthResult {
                        auth: ModelAuth {
                            api_key: Some(secrecy::SecretString::from(format!("marker-{name}"))),
                            base_url: Some(format!("https://{name}.test")),
                            ..ModelAuth::default()
                        },
                        env: None,
                        source: None,
                    }))
                })
            }),
        )
    };
    let replacement: Arc<dyn Provider> = Arc::new(recording_deferred_provider(
        "replaced",
        &model,
        &second,
        auth("second"),
    ));
    models.set_provider(Arc::clone(&replacement));
    let registry = Arc::downgrade(&models);
    let first = Arc::new(RecordingDeferredApi {
        on_capability: Some(Box::new(move || {
            registry
                .upgrade()
                .expect("registry")
                .set_provider(Arc::clone(&replacement));
        })),
        ..RecordingDeferredApi::new()
    });
    let original: Arc<dyn Provider> = Arc::new(recording_deferred_provider(
        "replaced",
        &model,
        &first,
        auth("first"),
    ));
    let fetch = models.fetch_deferred(&model, &handle, None);
    models.set_provider(Arc::clone(&original));
    assert_eq!(fetch.await.stop_reason, StopReason::Stop);
    assert_eq!(first.fetch_calls.lock().unwrap().len(), 1);
    assert!(second.fetch_calls.lock().unwrap().is_empty());
    let result = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(result.stop_reason, StopReason::Stop);
    let cancel = models.cancel_deferred(&model, &handle, None);
    models.set_provider(original);
    cancel.await.expect("cancel");
    assert_eq!(first.cancel_calls.lock().unwrap().len(), 1);
    assert!(second.cancel_calls.lock().unwrap().is_empty());
    models
        .cancel_deferred(&model, &handle, None)
        .await
        .expect("cancel");
    for (recorder, name) in [(first, "first"), (second, "second")] {
        let fetches = recorder.fetch_calls.lock().unwrap().clone();
        let cancels = recorder.cancel_calls.lock().unwrap().clone();
        assert_eq!((fetches.len(), cancels.len()), (1, 1));
        let observed = [
            (&fetches[0].0, &fetches[0].1.base),
            (&cancels[0].0, &cancels[0].1),
        ]
        .map(|(applied, options)| {
            (
                applied.base_url == format!("https://{name}.test"),
                options
                    .api_key
                    .as_ref()
                    .is_some_and(|key| key.expose_secret() == format!("marker-{name}")),
            )
        });
        assert_eq!(
            observed,
            [(true, true); 2],
            "{name} fetch and cancel URL/key ownership"
        );
    }
}

fn recording_deferred_provider(
    provider_id: &str,
    model: &Model,
    recorder: &Arc<RecordingDeferredApi>,
    auth: ApiKeyAuth,
) -> ovo_ai::provider::SpecProvider {
    create_provider(ProviderSpec {
        id: provider_id.to_owned(),
        name: None,
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(auth),
            oauth: None,
        },
        models: vec![AnyModel::Chat(Box::new(model.clone()))],
        api: Some(ApiDispatch::Single(recording_chat_api(recorder))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
    .unwrap_or_else(|error| panic!("provider: {error}"))
}

/// Fetch and cancel capability detection are independent bits. One bit must
/// not satisfy the other at either provider or API level.
#[tokio::test]
async fn deferred_fetch_and_cancel_capabilities_are_independent() {
    for (provider_id, fetch_supported, cancel_supported) in
        [("fetch-only", true, false), ("cancel-only", false, true)]
    {
        let models = models();
        let recorder = Arc::new(RecordingDeferredApi::with_support(
            fetch_supported,
            cancel_supported,
        ));
        let model = test_model(provider_id, "model-a");
        let provider = recording_deferred_provider(
            provider_id,
            &model,
            &recorder,
            env_key_auth(Some("ambient-key")),
        );
        models.set_provider(Arc::new(provider));
        let handle = DeferredHandle::new(provider_id, "model-a", "test-api", "response-1");

        let fetched = models.fetch_deferred(&model, &handle, None).await;
        if fetch_supported {
            assert_eq!(fetched.stop_reason, StopReason::Stop, "{fetched:?}");
        } else {
            assert_eq!(fetched.stop_reason, StopReason::Error, "{fetched:?}");
            assert_eq!(
                fetched.error_message.as_deref(),
                Some(
                    format!("Provider {provider_id} does not support deferred responses").as_str()
                )
            );
        }
        let cancelled = models.cancel_deferred(&model, &handle, None).await;
        if cancel_supported {
            assert!(cancelled.is_ok(), "{cancelled:?}");
        } else {
            let error = cancelled.unwrap_err();
            assert_eq!(error.code, ModelsErrorCode::Provider);
            assert_eq!(
                error.to_string(),
                format!("Provider {provider_id} does not support deferred responses")
            );
        }
        assert_eq!(
            recorder.fetch_calls.lock().unwrap().len(),
            usize::from(fetch_supported),
            "{provider_id} fetch dispatch count"
        );
        assert_eq!(
            recorder.cancel_calls.lock().unwrap().len(),
            usize::from(cancel_supported),
            "{provider_id} cancel dispatch count"
        );
    }
}

/// After auth succeeds, an offline adapter failure keeps ordinary deferred
/// error shapes: in-band for fetch and typed for cancel.
#[tokio::test]
async fn deferred_offline_adapter_errors_use_ordinary_dispatch_paths() {
    const PROVIDER: &str = "offline-deferred";
    let models = models();
    let recorder = Arc::new(RecordingDeferredApi::offline());
    let model = test_model(PROVIDER, "model-a");
    let provider = recording_deferred_provider(
        PROVIDER,
        &model,
        &recorder,
        env_key_auth(Some("ambient-key")),
    );
    models.set_provider(Arc::new(provider));
    let handle = DeferredHandle::new(PROVIDER, "model-a", "test-api", "response-1");

    let fetched = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(fetched.stop_reason, StopReason::Error, "{fetched:?}");
    assert_eq!(fetched.error_message.as_deref(), Some("fetch failed"));
    let cancelled = models
        .cancel_deferred(&model, &handle, None)
        .await
        .unwrap_err();
    assert_eq!(cancelled.code, ModelsErrorCode::Stream);
    assert_eq!(cancelled.to_string(), "fetch failed");
    assert_eq!(recorder.fetch_calls.lock().unwrap().len(), 1);
    assert_eq!(recorder.cancel_calls.lock().unwrap().len(), 1);
}

/// `faux-provider`'s `onResponse` — the callback fires on stream.
#[tokio::test]
async fn stream_invokes_on_response() {
    let calls = Arc::new(Mutex::new(Vec::<u16>::new()));
    let faux =
        faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux provider: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("hi")]),
    ))]);
    let model = models
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("model"));
    let calls2 = Arc::clone(&calls);
    let options = {
        let mut value = StreamOptions::default();
        value.on_response = Some(Arc::new(move |meta, _model| {
            let recorded = Arc::clone(&calls2);
            let status = meta.status;
            Box::pin(async move {
                recorded
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(status);
            })
        }));
        value
    };
    let stream = models.stream(&model, &text_context("x"), Some(options));
    let _ = stream.result().await;
    assert_eq!(
        *calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![200]
    );
}

/// `models-entry`'s `withClientIdentity` — request identity merges.
#[tokio::test]
async fn with_client_identity_carries() {
    let faux =
        faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux provider: {e}"));
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let identity = ClientIdentity {
        user_agent: None,
        version: Some(String::from("1.0")),
        attribution: None,
    };
    let wrapped = ovo_ai::models::with_client_identity(&models, identity);
    assert!(wrapped.get_provider("faux").is_some());
}

/// `models-runtime`'s `getAuth` — ambient env key resolves.
#[tokio::test]
async fn get_auth_resolves_env_key() {
    let faux =
        faux_provider(FauxOptions::default()).unwrap_or_else(|e| panic!("faux provider: {e}"));
    let mut env = std::collections::HashMap::new();
    env.insert(String::from("FAUX_API_KEY"), String::from("k-1"));
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.env = Some(Arc::new(ovo_ai::auth::env::MapEnv::new(env)));
        value
    });
    models.set_provider(Arc::clone(&faux.provider));
    let auth = models
        .get_auth(
            ProviderOrModel::Id("faux"),
            &AuthResolutionOverrides::default(),
        )
        .await;
    assert!(auth.is_ok(), "{auth:?}");
}

/// B1 — `withClientIdentity` wrappers share the `Registry`: mutations
/// through either handle are visible to the other.
#[tokio::test]
async fn wrapper_mutations_are_visible_both_ways() {
    let models = models();
    let wrapped = ovo_ai::models::with_client_identity(&models, ClientIdentity::default());
    models.set_provider(Arc::new(TestProvider::new("p-shared")));
    assert!(wrapped.get_provider("p-shared").is_some());
    wrapped.set_provider(Arc::new(TestProvider::new("p-wrapped")));
    assert!(models.get_provider("p-wrapped").is_some());
    wrapped.delete_provider("p-shared");
    assert!(models.get_provider("p-shared").is_none());
    models.delete_provider("p-wrapped");
    assert!(wrapped.get_provider("p-wrapped").is_none());
}

/// B1 — identity merges base → wrapper → options, field by field.
#[tokio::test]
async fn wrapper_identity_merges_three_levels() {
    use ovo_ai::identity::{ClientIdentity, UserAgentMode};
    let provider = Arc::new(TestProvider::new("p1"));
    let calls = Arc::clone(&provider.calls);
    let base = ClientIdentity {
        version: Some(String::from("a-base")),
        user_agent: Some(UserAgentMode::Custom(String::from("b-base"))),
        attribution: Some(Some(ovo_ai::identity::ClientAttribution {
            name: String::from("c-base"),
            url: String::from("https://base.test"),
            categories: None,
        })),
    };
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.identity = Some(base);
        value
    });
    models.set_provider(provider);
    let wrapped = ovo_ai::models::with_client_identity(
        &models,
        ClientIdentity {
            user_agent: Some(UserAgentMode::Custom(String::from("b-wrapper"))),
            attribution: Some(Some(ovo_ai::identity::ClientAttribution {
                name: String::from("c-wrapper"),
                url: String::from("https://wrapper.test"),
                categories: None,
            })),
            ..ClientIdentity::default()
        },
    );
    let model = test_model("p1", "model-a");
    let options = {
        let mut value = StreamOptions::default();
        value.identity = Some(ClientIdentity {
            attribution: Some(Some(ovo_ai::identity::ClientAttribution {
                name: String::from("c-options"),
                url: String::from("https://options.test"),
                categories: None,
            })),
            ..ClientIdentity::default()
        });
        value
    };
    let mut stream = wrapped.stream(&model, &context(), Some(options));
    while stream.next().await.is_some() {}
    let identity = calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .first()
        .and_then(|(_, o)| o.identity.clone())
        .unwrap_or_else(|| panic!("no identity"));
    assert_eq!(identity.version.as_deref(), Some("a-base"));
    assert!(matches!(
        identity.user_agent,
        Some(UserAgentMode::Custom(ref v)) if v == "b-wrapper"
    ));
    let attribution = identity
        .attribution
        .and_then(|a| a)
        .unwrap_or_else(|| panic!("no attribution"));
    assert_eq!(attribution.name, "c-options");

    // A wrapper of a wrapper composes the same way.
    let nested = ovo_ai::models::with_client_identity(
        &wrapped,
        ClientIdentity {
            attribution: Some(Some(ovo_ai::identity::ClientAttribution {
                name: String::from("c-nested"),
                url: String::from("https://nested.test"),
                categories: None,
            })),
            ..ClientIdentity::default()
        },
    );
    let mut nested_stream = nested.stream(&model, &context(), None);
    while nested_stream.next().await.is_some() {}
    let nested_identity = calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(1)
        .and_then(|(_, o)| o.identity.clone())
        .unwrap_or_else(|| panic!("no identity"));
    assert_eq!(nested_identity.version.as_deref(), Some("a-base"));
    assert!(matches!(
        nested_identity.user_agent,
        Some(UserAgentMode::Custom(ref v)) if v == "b-wrapper"
    ));
    let nested_attribution = nested_identity
        .attribution
        .and_then(|a| a)
        .unwrap_or_else(|| panic!("no attribution"));
    assert_eq!(nested_attribution.name, "c-nested");
}

/// B4 — `getAuth` merges `model.headers` over the resolved auth
/// headers for every model kind.
#[tokio::test]
async fn get_auth_merges_model_headers_per_kind() {
    let models = models();
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(env_key_auth(Some("env-key"))),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    let model_headers = |value: Value| {
        Some(
            json!({"x-model": value})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        )
    };
    let chat = AnyModel::Chat(Box::new({
        let mut m = test_model("p1", "chat-a");
        m.headers = model_headers(json!("chat-h"));
        m
    }));
    let (image, classifier) = test_non_chat_models();
    let image = AnyModel::Image(image);
    let classifier = AnyModel::Classifier(classifier);
    for (model, want) in [(&chat, "chat-h"), (&image, "img-h"), (&classifier, "cls-h")] {
        let resolution = models
            .get_auth(
                ProviderOrModel::Model(model),
                &AuthResolutionOverrides::default(),
            )
            .await
            .unwrap_or_else(|e| panic!("get_auth: {e}"))
            .unwrap_or_else(|| panic!("no resolution"));
        let headers = resolution
            .auth
            .headers
            .unwrap_or_else(|| panic!("no headers"));
        assert_eq!(
            headers.get("x-model").and_then(Value::as_str),
            Some(want),
            "{model:?}"
        );
    }
}

fn test_non_chat_models() -> (ImageModel, ClassifierModel) {
    let image = serde_json::from_value(json!({
        "type": "image", "id": "img", "name": "img", "api": "test-images",
        "provider": "p1", "baseUrl": "https://example.test/v1",
        "input": ["text"], "output": ["image"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "headers": {"x-model": "img-h"},
    }))
    .unwrap_or_else(|e| panic!("image: {e}"));
    let classifier = serde_json::from_value(json!({
        "type": "classifier", "id": "cls", "name": "cls",
        "api": "test-classifier", "provider": "p1",
        "baseUrl": "https://example.test/v1", "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 1000,
        "headers": {"x-model": "cls-h"},
    }))
    .unwrap_or_else(|e| panic!("classifier: {e}"));
    (image, classifier)
}

#[tokio::test]
async fn stream_simple_clears_transform_headers_and_image_classify_apply_auth_base_url() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let credentials = Arc::new(InMemoryCredentialStore::new());
    let mut setup = CreateModelsOptions::default();
    setup.credentials = Some(Arc::<InMemoryCredentialStore>::clone(&credentials));
    let models = create_models(setup);
    let mut provider = TestProvider::new("p1");
    provider.auth.api_key = Some(deferred_account_auth());
    let provider = Arc::new(provider);
    models.set_provider(Arc::<TestProvider>::clone(&provider));
    let chat = test_model("p1", "chat");
    let (image, classifier) = test_non_chat_models();
    let classify = ClassifierContext {
        state: Map::new(),
        images: None,
        questions: Map::new(),
    };
    for index in 0..3 {
        let account = format!("account-{index}");
        store_api_key_account(&credentials, "p1", &account, "test").await;
        let count = AtomicUsize::new(0);
        let mut options = RequestOptions::default();
        options.transform_headers = Some(Arc::new(move |mut headers| {
            headers.insert(
                "x-call".into(),
                json!(count.fetch_add(1, Ordering::Relaxed)),
            );
            Box::pin(std::future::ready(Ok(headers)))
        }));
        let mut simple = SimpleStreamOptions::default();
        simple
            .base
            .transform_headers
            .clone_from(&options.transform_headers);
        models
            .complete_simple(&chat, &context(), Some(simple))
            .await;
        models
            .generate_images(
                &image,
                &ImagesContext { input: vec![] },
                Some(options.clone()),
            )
            .await;
        models.classify(&classifier, &classify, Some(options)).await;

        let (model, recorded_simple) = provider
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[index]
            .clone();
        let non_chat = provider
            .non_chat_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let [(img_url, img), (cls_url, cls)] = &non_chat[index * 2..] else {
            panic!("expected image and classifier calls");
        };
        let url = format!("https://deferred.test/{account}");
        assert_eq!(
            [
                (&model.base_url, recorded_simple.transform_headers.is_some()),
                (img_url, img.transform_headers.is_some()),
                (cls_url, cls.transform_headers.is_some()),
            ],
            [(&url, false); 3]
        );
        for (i, headers) in [&recorded_simple.headers, &img.headers, &cls.headers]
            .into_iter()
            .enumerate()
        {
            assert_eq!(headers.as_ref().unwrap()["x-call"], i);
        }
    }
}

/// B5 — `ModelsStoreEntry.models` decodes an omitted type as chat,
/// drops unknown `type` elements, errors on malformed known-type
/// elements, and round-trips the optional remote validators verbatim.
#[test]
fn store_entry_drops_unknown_model_types() {
    let entry: ModelsStoreEntry = serde_json::from_value(json!({
        "models": [
            {
                "id": "omitted", "name": "omitted", "api": "test",
                "provider": "p", "baseUrl": "https://x.test",
                "reasoning": false, "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": 100, "maxTokens": 10,
            },
            {
                "type": "chat", "id": "c", "name": "c", "api": "test",
                "provider": "p", "baseUrl": "https://x.test",
                "reasoning": false, "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": 100, "maxTokens": 10,
            },
            {"type": "video", "id": "v", "name": "v"},
            {"type": 7, "id": "n", "name": "n"},
        ],
        "checkedAt": -12,
        "lastModified": 1_234_567_890_123_i64,
        "etag": "\"W/quoted\"",
    }))
    .unwrap_or_else(|e| panic!("entry: {e}"));
    assert_eq!(entry.models.len(), 2);
    assert!(
        entry
            .models
            .iter()
            .all(|model| matches!(model, AnyModel::Chat(_)))
    );
    assert_eq!(entry.checked_at, Some(-12));
    assert_eq!(entry.last_modified, Some(1_234_567_890_123));
    assert_eq!(entry.etag.as_deref(), Some("\"W/quoted\""));

    let roundtrip: ModelsStoreEntry = serde_json::from_str(
        &ovo_ai::json::to_string(&entry).unwrap_or_else(|e| panic!("serialize: {e}")),
    )
    .unwrap_or_else(|e| panic!("roundtrip: {e}"));
    assert_eq!(roundtrip, entry);

    let sparse: ModelsStoreEntry =
        serde_json::from_value(json!({"models": []})).unwrap_or_else(|e| panic!("sparse: {e}"));
    assert_eq!(sparse.checked_at, None);
    assert_eq!(sparse.last_modified, None);
    assert_eq!(sparse.etag, None);
    let sparse_json =
        ovo_ai::json::to_string(&sparse).unwrap_or_else(|e| panic!("sparse json: {e}"));
    assert_eq!(sparse_json, r#"{"models":[]}"#);

    let malformed = serde_json::from_value::<ModelsStoreEntry>(json!({
        "models": [{"type": "chat"}],
        "checkedAt": 0,
    }));
    assert!(malformed.is_err(), "malformed chat element must error");
}

/// B6 — cancelling `overrides.signal` rejects the resolution: the
/// outer `raceWithAbortSignal` settles before the abandoned resolver,
/// which upstream also leaves running.
#[tokio::test]
async fn resolver_honors_overrides_signal() {
    let models = models();
    let mut provider = TestProvider::new("p1");
    provider.auth = ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Cancellable",
            Arc::new(|input| {
                let signal = input.signal.clone();
                Box::pin(async move {
                    signal.cancelled().await;
                    Ok(None)
                })
            }),
        )),
        oauth: None,
    };
    models.set_provider(Arc::new(provider));
    let signal = CancellationToken::new();
    let cancel = signal.clone();
    tokio::spawn(async move {
        tokio::task::yield_now().await;
        cancel.cancel();
    });
    let overrides = AuthResolutionOverrides {
        signal: Some(signal),
        ..AuthResolutionOverrides::default()
    };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        models.get_auth(ProviderOrModel::Id("p1"), &overrides),
    )
    .await;
    let error = result
        .unwrap_or_else(|_| panic!("get_auth hung after signal cancel"))
        .expect_err("the race rejects with the abort error");
    assert_eq!(
        error.to_string(),
        "This operation was aborted",
        "raceWithAbortSignal rejection"
    );
}

/// B2 — providers refresh concurrently: two 400ms refreshes finish
/// in one 400ms window, not two.
#[tokio::test(start_paused = true)]
async fn refresh_runs_providers_concurrently() {
    let models = models();
    for id in ["slow-a", "slow-b"] {
        let mut provider = TestProvider::new(id);
        provider.refresh = Some(Arc::new(|context| {
            Box::pin(async move {
                if context.allow_network {
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                }
                Ok(())
            })
        }));
        models.set_provider(Arc::new(provider));
    }
    let start = tokio::time::Instant::now();
    let result = models.refresh(ModelsRefreshOptions::default()).await;
    let elapsed = start.elapsed();
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert_eq!(
        elapsed,
        std::time::Duration::from_millis(400),
        "{elapsed:?}"
    );
}

/// B2 — a static provider (no `refreshModels` hook) never touches
/// the models store.
#[tokio::test]
async fn static_provider_skips_store_read() {
    struct Counting {
        inner: InMemoryModelsStore,
        reads: Arc<Mutex<usize>>,
    }
    impl ModelsStore for Counting {
        fn read<'a>(
            &'a self,
            provider_id: &'a str,
            signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>> {
            Box::pin(async move {
                *self
                    .reads
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                self.inner.read(provider_id, signal).await
            })
        }
        fn write<'a>(
            &'a self,
            provider_id: &'a str,
            entry: &'a ModelsStoreEntry,
            signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<(), ModelsError>> {
            Box::pin(self.inner.write(provider_id, entry, signal))
        }
        fn delete<'a>(
            &'a self,
            provider_id: &'a str,
            signal: Option<&'a CancellationToken>,
        ) -> BoxFuture<'a, Result<(), ModelsError>> {
            Box::pin(self.inner.delete(provider_id, signal))
        }
    }
    let reads = Arc::new(Mutex::new(0usize));
    let store = Arc::new(Counting {
        inner: InMemoryModelsStore::new(),
        reads: Arc::clone(&reads),
    });
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.models_store = Some(store);
        value
    });
    // `TestProvider::new` leaves `refresh` unset — static.
    models.set_provider(Arc::new(TestProvider::new("static-only")));
    let result = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(result.errors.is_empty());
    assert_eq!(
        *reads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        0,
        "static provider must not read the store"
    );
}

/// B2 — `getAvailable` checks providers concurrently and keeps
/// order.
#[tokio::test(start_paused = true)]
async fn get_available_checks_providers_concurrently() {
    let models = models();
    for id in ["one", "two"] {
        let mut provider = TestProvider::new(id);
        provider.auth = ProviderAuth {
            api_key: Some(ApiKeyAuth::custom(
                "Slow",
                Arc::new(|_| {
                    Box::pin(async {
                        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                        Ok(Some(AuthResult {
                            auth: ModelAuth::default(),
                            env: None,
                            source: None,
                        }))
                    })
                }),
            )),
            oauth: None,
        };
        models.set_provider(Arc::new(provider));
    }
    let start = tokio::time::Instant::now();
    let available = models
        .get_available(None)
        .await
        .unwrap_or_else(|e| panic!("get_available: {e}"));
    assert_eq!(start.elapsed(), std::time::Duration::from_millis(400));
    let ids: Vec<&str> = available.iter().map(|m| m.provider.as_str()).collect();
    assert_eq!(ids, ["one", "two"]);
}

/// B3 — store read/write/delete failures propagate with the store's
/// `model_source` code.
#[tokio::test]
async fn store_failures_surface_in_refresh_errors() {
    for action in ["read", "write", "delete"] {
        let store = {
            struct Failing {
                inner: InMemoryModelsStore,
                fail: &'static str,
            }
            impl ModelsStore for Failing {
                fn read<'a>(
                    &'a self,
                    provider_id: &'a str,
                    signal: Option<&'a CancellationToken>,
                ) -> BoxFuture<'a, Result<Option<ModelsStoreEntry>, ModelsError>> {
                    Box::pin(async move {
                        if self.fail == "read" {
                            return Err(ModelsError::new(
                                ModelsErrorCode::ModelSource,
                                format!("{} failed", self.fail),
                            ));
                        }
                        self.inner.read(provider_id, signal).await
                    })
                }
                fn write<'a>(
                    &'a self,
                    provider_id: &'a str,
                    entry: &'a ModelsStoreEntry,
                    signal: Option<&'a CancellationToken>,
                ) -> BoxFuture<'a, Result<(), ModelsError>> {
                    Box::pin(async move {
                        if self.fail == "write" {
                            return Err(ModelsError::new(
                                ModelsErrorCode::ModelSource,
                                format!("{} failed", self.fail),
                            ));
                        }
                        self.inner.write(provider_id, entry, signal).await
                    })
                }
                fn delete<'a>(
                    &'a self,
                    provider_id: &'a str,
                    signal: Option<&'a CancellationToken>,
                ) -> BoxFuture<'a, Result<(), ModelsError>> {
                    Box::pin(async move {
                        if self.fail == "delete" {
                            return Err(ModelsError::new(
                                ModelsErrorCode::ModelSource,
                                format!("{} failed", self.fail),
                            ));
                        }
                        self.inner.delete(provider_id, signal).await
                    })
                }
            }
            Arc::new(Failing {
                inner: InMemoryModelsStore::new(),
                fail: action,
            })
        };
        let models = create_models({
            let mut value = CreateModelsOptions::default();
            value.models_store = Some(store);
            value
        });
        let mut provider = TestProvider::new("failer");
        let fail_action: &'static str = action;
        provider.refresh = Some(Arc::new(move |context| {
            Box::pin(async move {
                if !context.allow_network {
                    return Ok(());
                }
                let persist = match fail_action {
                    "write" => PersistAction::Write(ModelsStoreEntry {
                        models: vec![],
                        checked_at: Some(0),
                        last_modified: None,
                        etag: None,
                    }),
                    "delete" => PersistAction::Delete,
                    _ => PersistAction::Unchanged,
                };
                (context.publish)(ModelsPublication {
                    persist,
                    update: None,
                })
                .await?;
                Ok(())
            })
        }));
        models.set_provider(Arc::new(provider));
        let result = models.refresh(ModelsRefreshOptions::default()).await;
        let error = result
            .errors
            .get("failer")
            .unwrap_or_else(|| panic!("{action}: no error recorded"));
        assert_eq!(
            error.code,
            ModelsErrorCode::ModelSource,
            "{action}: {error:?}"
        );
    }
}

struct NoopChat;

impl ChatApi for NoopChat {
    fn stream(
        &self,
        model: &Model,
        _context: TranscriptContext,
        _options: StreamOptions,
    ) -> AssistantStream {
        AssistantStream::spawn(
            ovo_ai::types::message::AssistantMessage::empty(model, 0),
            8,
            |sender| async move {
                sender
                    .error(ovo_ai::stream::ErrorReason::Error, String::from("noop"))
                    .await
                    .ok();
            },
        )
        .unwrap_or_else(|e| panic!("{e}"))
    }
}

struct RecordingDeferredApi {
    on_capability: Option<Box<dyn Fn() + Send + Sync>>,
    fetch_calls: Arc<Mutex<Vec<(Model, DeferredFetchOptions)>>>,
    cancel_calls: Arc<Mutex<Vec<(Model, RequestOptions)>>>,
    fetch_supported: bool,
    cancel_supported: bool,
    offline: bool,
}

impl RecordingDeferredApi {
    fn new() -> Self {
        Self::with_support(true, true)
    }

    fn with_support(fetch_supported: bool, cancel_supported: bool) -> Self {
        Self {
            fetch_calls: Arc::new(Mutex::new(Vec::new())),
            cancel_calls: Arc::new(Mutex::new(Vec::new())),
            on_capability: None,
            fetch_supported,
            cancel_supported,
            offline: false,
        }
    }

    fn offline() -> Self {
        Self {
            offline: true,
            ..Self::new()
        }
    }
}

fn empty_terminal_stream(model: &Model) -> AssistantStream {
    AssistantStream::spawn(
        ovo_ai::types::message::AssistantMessage::empty(model, 0),
        8,
        |mut sender| async move {
            sender.start().await.ok();
            sender.done(DoneReason::Stop).await.ok();
        },
    )
    .unwrap_or_else(|error| panic!("terminal stream: {error}"))
}

impl ChatApi for RecordingDeferredApi {
    fn stream(
        &self,
        model: &Model,
        _context: TranscriptContext,
        _options: StreamOptions,
    ) -> AssistantStream {
        empty_terminal_stream(model)
    }

    fn supports_fetch_deferred(&self) -> bool {
        if let Some(hook) = &self.on_capability {
            hook();
        }
        self.fetch_supported
    }

    fn supports_cancel_deferred(&self) -> bool {
        if let Some(hook) = &self.on_capability {
            hook();
        }
        self.cancel_supported
    }

    fn fetch_deferred(
        &self,
        model: &Model,
        _handle: &DeferredHandle,
        options: DeferredFetchOptions,
        _timing: ovo_ai::stream::StreamTimingChain,
    ) -> Option<AssistantStream> {
        self.fetch_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((model.clone(), options.clone()));
        let model = model.clone();
        let offline = self.offline;
        Some(
            AssistantStream::spawn(
                ovo_ai::types::message::AssistantMessage::empty(&model, 0),
                8,
                move |mut sender| async move {
                    if offline {
                        sender
                            .error(
                                ovo_ai::stream::ErrorReason::Error,
                                String::from("fetch failed"),
                            )
                            .await
                            .ok();
                        return;
                    }
                    if let Some(on_response) = &options.base.on_response {
                        on_response(
                            &ovo_ai::options::ResponseMetadata {
                                status: 200,
                                headers: Map::new(),
                            },
                            &model,
                        )
                        .await;
                    }
                    sender.start().await.ok();
                    sender.done(DoneReason::Stop).await.ok();
                },
            )
            .unwrap_or_else(|error| panic!("deferred stream: {error}")),
        )
    }

    fn cancel_deferred(
        &self,
        model: &Model,
        _handle: &DeferredHandle,
        options: RequestOptions,
    ) -> Option<BoxFuture<'static, Result<(), ModelsError>>> {
        self.cancel_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((model.clone(), options.clone()));
        let model = model.clone();
        let offline = self.offline;
        Some(Box::pin(async move {
            if offline {
                return Err(ModelsError::new(ModelsErrorCode::Stream, "fetch failed"));
            }
            if let Some(on_response) = &options.on_response {
                on_response(
                    &ovo_ai::options::ResponseMetadata {
                        status: 200,
                        headers: Map::new(),
                    },
                    &model,
                )
                .await;
            }
            Ok(())
        }))
    }
}

/// `ApiKeyAuth.check` — `check_provider_auth` prefers the probe hook
/// over resolve, and probe errors propagate (models.ts L702-L715).
#[tokio::test]
async fn check_auth_uses_the_check_hook_and_propagates_its_errors() {
    let credentials: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::clone(&credentials));
        value
    });
    let mut probed = TestProvider::new("probed");
    probed.auth = ProviderAuth {
        api_key: Some(env_key_auth(None).with_check(Arc::new(|_input| {
            Box::pin(async { Ok(Some(String::from("configured API key"))) })
        }))),
        oauth: None,
    };
    models.set_provider(Arc::new(probed));
    let check = models
        .check_auth("probed")
        .await
        .unwrap_or_else(|e| panic!("check: {e}"));
    assert_eq!(
        check.map(|c| (c.source, c.kind.as_str())),
        Some((Some(String::from("configured API key")), "api_key"))
    );

    let mut failing = TestProvider::new("failing");
    failing.auth = ProviderAuth {
        api_key: Some(env_key_auth(None).with_check(Arc::new(|_input| {
            Box::pin(async { Err(String::from("probe boom")) })
        }))),
        oauth: None,
    };
    models.set_provider(Arc::new(failing));
    let error = models.check_auth("failing").await.err();
    let text = error.map_or_default(|e| e.to_string());
    assert!(
        text.contains("API key auth check failed for provider failing"),
        "{text}"
    );
    assert!(text.contains("probe boom"), "{text}");
}

/// B3 — a failed credential read surfaces `Auth` even while other providers wait.
#[tokio::test(start_paused = true)]
async fn credential_read_failure_surfaces_in_check_auth() {
    struct FailingStore;
    impl CredentialStore for FailingStore {
        fn read<'a>(
            &'a self,
            provider_id: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>>
        {
            if provider_id != "p1" {
                return Box::pin(std::future::pending());
            }
            Box::pin(async { Err(AuthError::Io(std::io::Error::other("boom"))) })
        }
        fn list(
            &self,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>>
        {
            Box::pin(async { Ok(Vec::new()) })
        }
        fn mutate<'a>(
            &'a self,
            _provider_id: &'a str,
            _f: ovo_ai::auth::store::CredentialMutation,
        ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>>
        {
            Box::pin(async { Ok(None) })
        }
        fn delete<'a>(
            &'a self,
            _provider_id: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
            Box::pin(async { Ok(()) })
        }
    }
    let models = create_models({
        let mut value = CreateModelsOptions::default();
        value.credentials = Some(Arc::new(FailingStore));
        value
    });
    for index in 0..40 {
        models.set_provider(Arc::new(TestProvider::new(&format!("waiting-{index}"))));
    }
    models.set_provider(Arc::new(TestProvider::new("p1")));
    let error = models
        .check_auth("p1")
        .await
        .expect_err("credential read failure must surface");
    assert_eq!(error.code, ModelsErrorCode::Auth);
    assert!(
        error
            .to_string()
            .contains("Credential store read failed for p1"),
        "{error}"
    );
    let listing = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        models.get_available(None),
    )
    .await
    .expect("a failed scan must not wait for other readers")
    .expect_err("the scan must report the store failure");
    assert_eq!(listing.code, error.code);
    assert_eq!(listing.to_string(), error.to_string());
}

/// Cancelling the caller mid-refresh resolves `aborted`, records no
/// provider error, and leaves the controller map clean so a later
/// refresh runs and publishes normally.
#[tokio::test]
async fn cancelled_refresh_leaves_no_controller_or_errors() {
    let gate = Arc::new(tokio::sync::Notify::new());
    let blocked = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let published = Arc::new(Mutex::new(0usize));
    let models = models();
    let mut provider = TestProvider::new("cancellable");
    {
        let gate = Arc::clone(&gate);
        let blocked = Arc::clone(&blocked);
        let published = Arc::clone(&published);
        provider.refresh = Some(Arc::new(move |context| {
            let gate = Arc::clone(&gate);
            let blocked = Arc::clone(&blocked);
            let published = Arc::clone(&published);
            Box::pin(async move {
                if context.allow_network && blocked.swap(false, std::sync::atomic::Ordering::SeqCst)
                {
                    gate.notified().await;
                }
                (context.publish)(ModelsPublication {
                    persist: PersistAction::Write(ModelsStoreEntry {
                        models: vec![],
                        checked_at: Some(0),
                        last_modified: None,
                        etag: None,
                    }),
                    update: Some(Box::new(move || {
                        *published
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                    })),
                })
                .await?;
                Ok(())
            })
        }));
    }
    models.set_provider(Arc::new(provider));
    let caller = CancellationToken::new();
    let refresh = {
        let models = Arc::clone(&models);
        let caller = caller.clone();
        tokio::spawn(async move {
            models
                .refresh({
                    let mut value = ModelsRefreshOptions::default();
                    value.signal = Some(caller);
                    value
                })
                .await
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    caller.cancel();
    let result = refresh.await.unwrap_or_else(|e| panic!("refresh: {e}"));
    assert!(result.aborted, "{result:?}");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    // A following refresh runs and publishes normally — a leaked
    // controller would corrupt its supersede bookkeeping.
    let second = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(!second.aborted);
    assert!(second.errors.is_empty(), "{:?}", second.errors);
    assert!(
        *published
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            > 0,
        "second refresh must publish"
    );
    let _ = gate;
}

/// D3 — repeated `get_all_models` calls share one snapshot until a
/// publication replaces the overlay.
#[tokio::test]
async fn catalog_snapshots_are_shared_until_publication() {
    let spec = ProviderSpec {
        id: String::from("snapshot"),
        name: None,
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: Some(ApiKeyAuth::custom(
                "Test",
                Arc::new(|_| {
                    Box::pin(async {
                        Ok(Some(AuthResult {
                            auth: ModelAuth::default(),
                            env: None,
                            source: None,
                        }))
                    })
                }),
            )),
            oauth: None,
        },
        models: vec![AnyModel::Chat(Box::new(test_model("snapshot", "base")))],
        api: Some(ApiDispatch::Single(Arc::new(NoopChat))),
        images: std::collections::BTreeMap::new(),
        classifiers: std::collections::BTreeMap::new(),
        fetch_models: Some(Arc::new(|_context| {
            Box::pin(async move { vec![AnyModel::Chat(Box::new(test_model("snapshot", "new")))] })
        })),
        filter_models: None,
        filter_all_models: None,
    };
    let provider: Arc<dyn Provider> =
        Arc::new(create_provider(spec).unwrap_or_else(|e| panic!("spec: {e}")));
    let models = models();
    models.set_provider(Arc::clone(&provider));
    let arc1 = provider.get_all_models();
    let arc2 = provider.get_all_models();
    assert!(Arc::ptr_eq(&arc1, &arc2), "snapshot must be shared");
    let result = models.refresh(ModelsRefreshOptions::default()).await;
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let arc3 = provider.get_all_models();
    assert!(
        !Arc::ptr_eq(&arc1, &arc3),
        "publication must rebuild the snapshot"
    );
    assert!(
        arc3.iter().any(|m| match m {
            AnyModel::Chat(m) => m.id == "new",
            _ => false,
        }),
        "new model must appear after publish"
    );
}

#[tokio::test]
async fn overlay_provider_replaces_the_catalog_and_delegates_requests() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    let mut chat = faux.models()[0].clone();
    chat.id = String::from("overridden");
    chat.name = String::from("Overridden model");
    let image: AnyModel = serde_json::from_value(json!({
        "id": "image-1",
        "name": "Image model",
        "api": "openrouter-images",
        "provider": "faux",
        "baseUrl": "https://example.test/v1",
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "type": "image",
        "output": ["image"]
    }))
    .unwrap_or_else(|error| panic!("image model: {error}"));
    let mut overlay = ModelOverlay::new(vec![AnyModel::Chat(Box::new(chat)), image]);
    overlay.name = Some(String::from("Overlay provider"));
    overlay.base_url = Some(String::from("https://overlay.example.test"));
    let provider = overlay_models(Arc::clone(&faux.provider), overlay);

    assert_eq!(provider.id(), "faux");
    assert_eq!(provider.name(), "Overlay provider");
    assert_eq!(provider.base_url(), Some("https://overlay.example.test"));
    assert_eq!(provider.get_models().len(), 1);
    assert_eq!(provider.get_all_models().len(), 2);

    let models = models();
    models.set_provider(provider);
    let model = models
        .get_model("faux", "overridden")
        .unwrap_or_else(|| panic!("overridden model"));
    assert_eq!(model.name, "Overridden model");
    assert_eq!(models.get_models(Some("faux")).len(), 1);
    assert_eq!(models.get_all_models(Some("faux")).len(), 2);

    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("through the base")]),
    ))]);
    let stream = models.stream(&model, &context(), None);
    let result = stream.result().await;
    assert_eq!(result.stop_reason, StopReason::Stop);
}

#[tokio::test]
async fn overlay_provider_forwards_deferred_requests() {
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    let mut overlaid = faux.models()[0].clone();
    overlaid.id = String::from("overridden");
    let provider = overlay_models(
        Arc::clone(&faux.provider),
        ModelOverlay::new(vec![AnyModel::Chat(Box::new(overlaid))]),
    );
    assert!(provider.supports_fetch_deferred());
    assert!(provider.supports_cancel_deferred());
    let models = models();
    models.set_provider(provider);
    let model = models
        .get_model("faux", "overridden")
        .unwrap_or_else(|| panic!("overridden model"));
    faux.set_responses(vec![FauxResponseStep::Message(Box::new(
        faux_assistant_message(vec![faux_text("deferred through overlay")]),
    ))]);
    let mut submit = SimpleStreamOptions::default();
    submit.deferred = Some(DeferredRequest::Enabled(true));
    let submitted = models
        .stream_simple(&model, &context(), Some(submit))
        .result()
        .await;
    let handle = submitted
        .deferred
        .clone()
        .unwrap_or_else(|| panic!("submission handle"));
    let fetched = models.fetch_deferred(&model, &handle, None).await;
    assert_eq!(fetched.stop_reason, StopReason::Stop, "{fetched:?}");
    models
        .cancel_deferred(&model, &handle, None)
        .await
        .unwrap_or_else(|error| panic!("cancel through overlay: {error}"));
    assert_eq!(
        faux.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancelled_deferred,
        vec![handle]
    );
}

struct CodexRecorder(TestProvider);
impl ChatApi for CodexRecorder {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        self.0.stream(model, context, options)
    }
}

fn codex_registry(
    credentials: Arc<dyn CredentialStore>,
    model: &Model,
    recorder: Arc<CodexRecorder>,
) -> Arc<Models> {
    use std::collections::BTreeMap;

    use ovo_ai::provider::{ApiDispatch, ProviderSpec, create_provider};
    let mut options = CreateModelsOptions::default();
    options.credentials = Some(credentials);
    let models = create_models(options);
    let http = Arc::new(ovo_ai::http::client::HttpClient::new(
        ovo_ai::http::client::HttpClientConfig::default(),
    ));
    let oauth = ovo_ai::auth::resolve::openai_codex_oauth(&http, &ovo_ai::auth::system_clock());
    assert_eq!(
        oauth.name, "OpenAI (ChatGPT Plus/Pro)",
        "OAuth display name"
    );
    let provider = create_provider(ProviderSpec {
        id: model.provider.as_str().into(),
        name: None,
        base_url: None,
        headers: None,
        auth: ProviderAuth {
            api_key: None,
            oauth: Some(oauth),
        },
        models: vec![AnyModel::Chat(Box::new(model.clone()))],
        api: Some(ApiDispatch::Single(recorder)),
        images: BTreeMap::new(),
        classifiers: BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    })
    .unwrap_or_else(|e| panic!("{e}"));
    models.set_provider(Arc::new(provider));
    models
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_stored_oauth_resolution() {
    const ID: &str = "openai-codex";
    const FUTURE: f64 = 4_102_444_800_000.0;
    let recorder = Arc::new(CodexRecorder(TestProvider::new(ID)));
    let model = test_model(ID, "codex");
    let start = |credentials| codex_registry(credentials, &model, Arc::clone(&recorder));
    let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let models = start(Arc::clone(&store));
    let overrides = AuthResolutionOverrides {
        api_key: Some("caller".into()),
        ..AuthResolutionOverrides::default()
    };
    let mut options = StreamOptions::default();
    options.api_key = overrides.api_key.clone();
    for credential in [
        None,
        Some(Credential::ApiKey(ApiKeyCredential {
            key: Some("wrong".into()),
            env: None,
        })),
    ] {
        if let Some(c) = credential {
            store
                .modify(ID, Box::new(move |_| Box::pin(async move { Ok(Some(c)) })))
                .await
                .unwrap();
        }
        assert!(
            models
                .get_auth(ProviderOrModel::Id(ID), &overrides)
                .await
                .unwrap()
                .is_none()
        );
        let result = models
            .complete(&model, &context(), Some(options.clone()))
            .await;
        assert_eq!(
            result.error_message.as_deref(),
            Some("Provider is not configured: openai-codex")
        );
    }
    let credential = |access: &str, expires| {
        Credential::OAuth(OAuthCredential {
            access: access.into(),
            refresh: "private-refresh".into(),
            expires,
            extra: json!({"accountId":"private-account"})
                .as_object()
                .unwrap()
                .clone(),
            key_order: vec![],
        })
    };
    // Rotation mechanics (stale, empty, concurrent, transport shapes)
    // are the oauth_rotation acceptance. Here the fresh-credential
    // paths stay offline: a fresh token resolves without any exchange
    // and `check_auth` never refreshes.
    let first = credential("first-access", FUTURE);
    let first_seed = first.clone();
    store
        .modify(
            ID,
            Box::new(move |_| Box::pin(async move { Ok(Some(first_seed)) })),
        )
        .await
        .unwrap();
    let snapshot = models
        .get_auth(ProviderOrModel::Id(ID), &overrides)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.source.as_deref(), Some("OAuth"));
    assert!(snapshot.env.is_none());
    let second_seed = credential("second-access", FUTURE);
    store
        .modify(
            ID,
            Box::new(move |_| Box::pin(async move { Ok(Some(second_seed)) })),
        )
        .await
        .unwrap();
    for registry in [models, start(store)] {
        let result = registry
            .complete(&model, &context(), Some(options.clone()))
            .await;
        assert_eq!(result.stop_reason, StopReason::Stop);
    }
    assert!(
        snapshot
            .auth
            .api_key
            .as_ref()
            .is_some_and(|key| key.expose_secret() == "first-access")
    );
    let debug = format!("{first:?} {snapshot:?}");
    for secret in ["first-access", "private-refresh", "private-account"] {
        assert!(!debug.contains(secret));
    }
    let error = start(Arc::new(FailingStore))
        .get_auth(ProviderOrModel::Id(ID), &overrides)
        .await
        .unwrap_err();
    assert_eq!(error.code, ModelsErrorCode::Auth);
    assert_eq!(
        error.to_string(),
        "Credential store read failed for openai-codex"
    );
    let calls = recorder.0.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert!(
        calls
            .iter()
            .all(|(_, o)| o.api_key.as_ref().unwrap().expose_secret() == "second-access")
    );
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_transforms_wire() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let seen_req = Arc::new(Mutex::new(String::new()));
    let hits_srv = Arc::clone(&hits);
    let seen_srv = Arc::clone(&seen_req);
    let server = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let mut buf = vec![0u8; 8192];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            *seen_srv.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).into_owned();
            let body = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude\",\"stop_reason\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\ndata: {\"type\":\"message_stop\"}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(resp.as_bytes()).await.ok();
        }
    });

    let api_marker = format!("sk-marker-api-{}", std::process::id());
    let hdr_marker = format!("hdr-marker-{}", std::process::id());
    let http = Arc::new(ovo_ai::http::client::HttpClient::new(
        ovo_ai::http::client::HttpClientConfig::default(),
    ));
    let mut create = CreateModelsOptions::default();
    create.credentials = Some(Arc::new(InMemoryCredentialStore::default()));
    let models = ovo_ai::providers::builtin_models(create, &http).unwrap();
    let mut model = models
        .get_models(Some("anthropic"))
        .into_iter()
        .next()
        .expect("anthropic model");
    model.base_url = format!("http://{addr}");
    let mut model_hdrs = Map::new();
    model_hdrs.insert(String::from("X-Model-Default"), json!("from-model"));
    model.headers = Some(model_hdrs);

    let make_opts = |key: &str, hdr: &str| {
        let mut opts = SimpleStreamOptions::default();
        opts.base.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        let mut hdrs = Map::new();
        hdrs.insert(String::from("x-secret-marker"), json!(hdr));
        opts.base.headers = Some(hdrs);
        opts
    };

    // 1. Rejected header transform makes zero HTTP attempts and leaks no marker.
    let mut bad_hdr = make_opts(&api_marker, &hdr_marker);
    bad_hdr.base.transform_headers = Some(Arc::new(|_| {
        Box::pin(async { Err(ovo_ai::options::TransformError) })
    }));
    let hdr_msg = models
        .complete_simple(&model, &context(), Some(bad_hdr))
        .await;
    assert_eq!(hdr_msg.stop_reason, StopReason::Error);
    assert_eq!(
        hdr_msg.error_message.as_deref(),
        Some("extension transform failed")
    );
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    let hdr_dumped = format!("{hdr_msg:?}");
    assert!(!hdr_dumped.contains(&api_marker) && !hdr_dumped.contains(&hdr_marker));

    // 2. Rejected payload transform makes zero HTTP attempts and leaks no marker.
    let mut bad_body = make_opts(&api_marker, &hdr_marker);
    bad_body.base.on_payload = Some(Arc::new(|_, _| {
        Box::pin(async { Err(ovo_ai::options::TransformError) })
    }));
    let body_msg = models
        .complete_simple(&model, &context(), Some(bad_body))
        .await;
    assert_eq!(body_msg.stop_reason, StopReason::Error);
    assert_eq!(
        body_msg.error_message.as_deref(),
        Some("extension transform failed")
    );
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    let body_dumped = format!("{body_msg:?}");
    assert!(!body_dumped.contains(&api_marker) && !body_dumped.contains(&hdr_marker));

    // 3. Valid transforms rewrite outgoing headers, suppress via null, and rewrite payload.
    let mut good = make_opts(&api_marker, &hdr_marker);
    good.base.transform_headers = Some(Arc::new(|mut h| {
        Box::pin(async move {
            h.insert(String::from("x-ext-applied"), json!("yes"));
            h.insert(String::from("x-model-default"), Value::Null);
            Ok(h)
        })
    }));
    good.base.on_payload = Some(Arc::new(|p, _| {
        let mut next = p.clone();
        if let Some(obj) = next.as_object_mut() {
            obj.insert(String::from("ext_field"), json!("rewritten"));
        }
        Box::pin(async move { Ok(Some(next)) })
    }));
    let _ = models.complete_simple(&model, &context(), Some(good)).await;
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let raw = seen_req.lock().unwrap().to_ascii_lowercase();
    assert!(raw.contains("x-ext-applied: yes"), "{raw}");
    assert!(
        !raw.contains("x-model-default"),
        "null tombstone failed to suppress model header: {raw}"
    );
    assert!(raw.contains("\"ext_field\":\"rewritten\""), "{raw}");

    server.abort();
}

/// parity: AI-AUTH-OAUTH
mod oauth_rotation_support {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use ovo_ai::auth::resolve::{AuthClock, OAuthAuth, OauthRefresh};
    use ovo_ai::auth::types::{ModelAuth, OAuthCredential};
    use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
    use ovo_ai::provider::ProviderAuth;
    use secrecy::{ExposeSecret, SecretString};
    use serde_json::Map;

    use super::{TestProvider, env_key_auth};

    /// The frozen decision instant for every rotation scenario.
    pub(crate) const NOW: f64 = 1_800_000_000_000.0;

    pub(crate) fn frozen_clock() -> AuthClock {
        Arc::new(|| NOW)
    }

    pub(crate) fn oauth_credential(access: &str, refresh: &str, expires: f64) -> OAuthCredential {
        OAuthCredential {
            access: SecretString::from(access.to_owned()),
            refresh: SecretString::from(refresh.to_owned()),
            expires,
            extra: Map::new(),
            key_order: Vec::new(),
        }
    }

    pub(crate) fn access_of(credential: &OAuthCredential) -> String {
        ExposeSecret::expose_secret(&credential.access).to_owned()
    }

    /// What the scripted exchange does when entered.
    pub(crate) enum Exchange {
        /// Return a rotated credential immediately.
        Rotate,
        /// Fail immediately with the given secret-bearing message.
        Fail(&'static str),
        /// Announce the entry, wait for the release, then rotate.
        /// `notify_one` stores a permit, so neither direction can be
        /// missed no matter which side arrives first.
        Gated {
            entered: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        },
        /// Never answer unless the exchange signal cancels it.
        UntilCancelled,
        /// Rotate, but the new token expires almost immediately.
        RotateTooSoon,
    }

    /// Records every exchange entry and runs the next scripted step.
    #[derive(Clone)]
    pub(crate) struct ScriptedRefresh {
        pub(crate) calls: Arc<Mutex<Vec<String>>>,
        steps: Arc<Mutex<VecDeque<Exchange>>>,
    }

    impl ScriptedRefresh {
        pub(crate) fn new(steps: Vec<Exchange>) -> Self {
            Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                steps: Arc::new(Mutex::new(steps.into_iter().collect())),
            }
        }

        pub(crate) fn count(&self) -> usize {
            self.calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len()
        }

        pub(crate) fn handler(&self) -> OauthRefresh {
            let calls = Arc::clone(&self.calls);
            let steps = Arc::clone(&self.steps);
            Arc::new(move |credential, signal| {
                let step = steps
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pop_front()
                    .unwrap_or(Exchange::Rotate);
                calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(access_of(&credential));
                Box::pin(async move {
                    match step {
                        Exchange::Rotate => Ok(rotated_credential(false)),
                        Exchange::RotateTooSoon => Ok(rotated_credential(true)),
                        Exchange::Fail(message) => {
                            Err(ModelsError::new(ModelsErrorCode::Oauth, message))
                        }
                        Exchange::Gated { entered, release } => {
                            entered.notify_one();
                            release.notified().await;
                            Ok(rotated_credential(false))
                        }
                        Exchange::UntilCancelled => {
                            signal.cancelled().await;
                            Err(ModelsError::new(ModelsErrorCode::Oauth, "exchange aborted"))
                        }
                    }
                })
            })
        }
    }

    /// The rotation result: one hour of validity from the frozen
    /// instant, or nearly none for the too-soon step.
    pub(crate) fn rotated_credential(too_soon: bool) -> OAuthCredential {
        oauth_credential(
            "rotated-access",
            "rotated-refresh",
            NOW + if too_soon { 1_000.0 } else { 3_600_000.0 },
        )
    }

    /// The OAuth handler shape the tests share: `to_auth` mirrors the
    /// upstream access-token pass-through.
    pub(crate) fn test_oauth(refresh: OauthRefresh) -> OAuthAuth {
        OAuthAuth {
            name: String::from("Test OAuth"),
            is_subscription: false,
            login_label: None,
            signed_in_label: None,
            login: None,
            to_auth: Arc::new(|credential| {
                let access = credential.access.clone();
                Box::pin(async move {
                    Ok(ModelAuth {
                        api_key: Some(access),
                        ..ModelAuth::default()
                    })
                })
            }),
            refresh,
        }
    }

    /// A provider whose only auth is the scripted OAuth handler.
    pub(crate) fn oauth_provider(id: &str, refresh: OauthRefresh) -> TestProvider {
        let mut provider = TestProvider::new(id);
        provider.auth = ProviderAuth {
            api_key: None,
            oauth: Some(test_oauth(refresh)),
        };
        provider
    }

    /// A provider with ambient env auth alongside the scripted OAuth
    /// handler — proves the resolution never falls back.
    pub(crate) fn oauth_provider_with_env_key(id: &str, refresh: OauthRefresh) -> TestProvider {
        let mut provider = TestProvider::new(id);
        provider.auth = ProviderAuth {
            api_key: Some(env_key_auth(Some("ambient-key"))),
            oauth: Some(test_oauth(refresh)),
        };
        provider
    }
}

/// parity: AI-AUTH-OAUTH — shared scenario harness.
mod oauth_rotation_rig {
    use std::sync::Arc;

    use ovo_ai::auth::resolve::AuthResolutionOverrides;
    use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore};
    use ovo_ai::auth::types::{AuthResult, Credential};
    use ovo_ai::models::ProviderOrModel;
    use ovo_ai::models::{CreateModelsOptions, Models, create_models};
    use secrecy::ExposeSecret;

    use super::oauth_rotation_support::{
        Exchange, ScriptedRefresh, frozen_clock, oauth_credential, oauth_provider,
    };

    pub(crate) const PROVIDER: &str = "rotating";

    /// A registry wired to an in-memory store under the frozen clock,
    /// with the scripted OAuth provider installed.
    pub(crate) struct Rig {
        pub(crate) models: Arc<Models>,
        pub(crate) store: Arc<dyn CredentialStore>,
        pub(crate) scripted: ScriptedRefresh,
    }

    impl Rig {
        pub(crate) fn new(steps: Vec<Exchange>) -> Self {
            Self::with_store(steps, Arc::new(InMemoryCredentialStore::new()))
        }

        pub(crate) fn with_store(steps: Vec<Exchange>, store: Arc<dyn CredentialStore>) -> Self {
            let scripted = ScriptedRefresh::new(steps);
            let mut options = CreateModelsOptions::default();
            options.credentials = Some(Arc::clone(&store));
            options.clock = Some(frozen_clock());
            let models = create_models(options);
            oauth_provider(PROVIDER, scripted.handler()).set(&models);
            Self {
                models,
                store,
                scripted,
            }
        }

        /// Seed the stored credential at `expires`.
        pub(crate) async fn seed(&self, expires: f64) {
            self.store
                .modify(
                    PROVIDER,
                    Box::new(move |_current| {
                        Box::pin(async move {
                            Ok(Some(Credential::OAuth(oauth_credential(
                                "stale-access",
                                "stale-refresh",
                                expires,
                            ))))
                        })
                    }),
                )
                .await
                .unwrap_or_else(|error| panic!("seed: {error}"));
        }

        pub(crate) async fn resolve(
            &self,
        ) -> Result<Option<AuthResult>, ovo_ai::models_error::ModelsError> {
            self.models
                .get_auth(
                    ProviderOrModel::Id(PROVIDER),
                    &AuthResolutionOverrides::default(),
                )
                .await
        }

        /// The stored credential's access token.
        pub(crate) async fn stored_access(&self) -> String {
            let stored = self
                .store
                .read(PROVIDER)
                .await
                .unwrap_or_else(|error| panic!("read: {error}"))
                .unwrap_or_else(|| panic!("stored credential"));
            let Credential::OAuth(stored) = stored else {
                panic!("expected oauth credential");
            };
            super::oauth_rotation_support::access_of(&stored)
        }
    }

    /// The resolved access token out of a `get_auth` result.
    pub(crate) fn resolved_access(result: Option<AuthResult>) -> Option<String> {
        result
            .and_then(|r| r.auth.api_key)
            .map(|key| ExposeSecret::expose_secret(&key).to_owned())
    }
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_rotation_replays_pi() {
    use oauth_rotation_rig::{PROVIDER, Rig, resolved_access};
    use oauth_rotation_support::{
        Exchange, NOW, access_of, frozen_clock, oauth_credential, oauth_provider,
    };

    for case in ovo_testkit::support::vector_cases("vectors/ai/auth-oauth.json") {
        let signal = CancellationToken::new();
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let event = case["event"].as_str().unwrap();
        let steps = match event {
            "stop" => {
                signal.cancel();
                vec![]
            }
            "resolve" => vec![],
            "switch" | "delete" | "late" => vec![Exchange::Gated {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            }],
            _ => panic!("unknown event {event}"),
        };
        let rig = Rig::new(steps);
        if let Some(remaining) = case["remaining"].as_f64() {
            rig.seed(NOW + remaining).await;
        }
        let overrides = AuthResolutionOverrides {
            signal: Some(signal.clone()),
            ..AuthResolutionOverrides::default()
        };
        let request = rig
            .models
            .get_auth(ProviderOrModel::Id(PROVIDER), &overrides);
        tokio::pin!(request);
        let outcome = tokio::select! {
            result = &mut request => result,
            () = entered.notified() => {
                signal.cancel();
                request.await
            }
        };
        let first = match outcome {
            Ok(auth) => resolved_access(auth),
            Err(error) => {
                assert_eq!(error.to_string(), "This operation was aborted");
                Some("aborted".to_owned())
            }
        };
        let compete = async {
            match event {
                "delete" => rig.models.logout(PROVIDER, None).await.unwrap(),
                "switch" => {
                    let replacement = oauth_credential("replacement", "next", NOW + 3_600_000.0);
                    rig.store
                        .modify(
                            PROVIDER,
                            Box::new(move |_| {
                                Box::pin(async move { Ok(Some(Credential::OAuth(replacement))) })
                            }),
                        )
                        .await
                        .unwrap();
                }
                _ => {
                    rig.store
                        .modify(PROVIDER, Box::new(|_| Box::pin(async { Ok(None) })))
                        .await
                        .unwrap();
                }
            }
        };
        tokio::join!(biased; compete, async { release.notify_one() });
        let post = match rig.store.read(PROVIDER).await.unwrap() {
            Some(Credential::OAuth(credential)) => Some(access_of(&credential)),
            None => None,
            _ => panic!("unexpected credential kind"),
        };
        let mut options = CreateModelsOptions::default();
        options.credentials = Some(Arc::clone(&rig.store));
        options.clock = Some(frozen_clock());
        let restart = create_models(options);
        oauth_provider(PROVIDER, rig.scripted.handler()).set(&restart);
        let repeat = restart
            .get_auth(
                ProviderOrModel::Id(PROVIDER),
                &AuthResolutionOverrides::default(),
            )
            .await
            .unwrap();
        let actual = json!({
            "first": first, "post": post, "repeat": resolved_access(repeat),
            "exchanges": *rig.scripted.calls.lock().unwrap(),
        });
        assert_eq!(actual, case["expected"], "{}", case["name"]);
    }
}

/// The acceptance boundary rows: 300000 ms remaining rotates,
/// 300001 ms does not.
async fn oauth_rotation_boundary_row(remaining: f64, expect_rotation: bool) {
    use oauth_rotation_rig::{Rig, resolved_access};
    use oauth_rotation_support::{Exchange, NOW};

    let rig = Rig::new(vec![Exchange::Rotate]);
    rig.seed(NOW + remaining).await;
    let result = rig
        .resolve()
        .await
        .unwrap_or_else(|error| panic!("boundary {remaining}: {error}"));
    assert_eq!(
        rig.scripted.count(),
        usize::from(expect_rotation),
        "exchange count at {remaining} ms remaining"
    );
    let expected = if expect_rotation {
        "rotated-access"
    } else {
        "stale-access"
    };
    assert_eq!(
        resolved_access(result).as_deref(),
        Some(expected),
        "resolution at {remaining} ms remaining"
    );
    assert_eq!(
        rig.stored_access().await,
        expected,
        "stored credential at {remaining} ms remaining"
    );
}

/// Two concurrent resolutions over one stale generation exchange
/// exactly once; both resolve with the rotated token.
async fn oauth_rotation_concurrent_rotate_once() {
    use oauth_rotation_rig::{Rig, resolved_access};
    use oauth_rotation_support::{Exchange, NOW};

    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let rig = Rig::new(vec![Exchange::Gated {
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    }]);
    rig.seed(NOW).await;
    let first = {
        let models = Arc::clone(&rig.models);
        tokio::spawn(async move {
            models
                .get_auth(
                    ProviderOrModel::Id("rotating"),
                    &AuthResolutionOverrides::default(),
                )
                .await
        })
    };
    let second = {
        let models = Arc::clone(&rig.models);
        tokio::spawn(async move {
            models
                .get_auth(
                    ProviderOrModel::Id("rotating"),
                    &AuthResolutionOverrides::default(),
                )
                .await
        })
    };
    // The entry announcement proves the one shared exchange is in
    // flight; both resolutions are inside it or behind the lock.
    entered.notified().await;
    release.notify_one();
    for (name, task) in [("first", first), ("second", second)] {
        let outcome = task
            .await
            .unwrap_or_else(|error| panic!("{name} task join: {error}"));
        let result = outcome.unwrap_or_else(|error| panic!("{name} resolution: {error}"));
        assert_eq!(
            resolved_access(result).as_deref(),
            Some("rotated-access"),
            "{name} sees the rotated token"
        );
    }
    assert_eq!(rig.scripted.count(), 1, "exactly one exchange");
    assert_eq!(
        rig.stored_access().await,
        "rotated-access",
        "stored rotation"
    );
}

/// Offline/rejected/malformed refresh yields the uniform OAuth error
/// without the cause, never falls back to ambient keys, and leaves the
/// stored credential untouched.
async fn oauth_rotation_failed_refresh() {
    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::{Exchange, NOW, oauth_provider_with_env_key};

    let rig = Rig::new(vec![Exchange::Fail("server-secret-cause")]);
    // Reinstall the provider with an ambient API key next to the OAuth
    // handler: the resolution must not fall back to it.
    oauth_provider_with_env_key("rotating", rig.scripted.handler()).set(&rig.models);
    rig.seed(NOW).await;
    let error = match rig.resolve().await {
        Err(error) => error,
        Ok(result) => panic!("the failed rotation must surface, got {result:?}"),
    };
    assert_eq!(error.code, ModelsErrorCode::Oauth, "error code");
    assert_eq!(
        error.to_string(),
        "OAuth refresh failed for rotating",
        "uniform refresh failure text"
    );
    assert!(
        !error.to_string().contains("server-secret-cause"),
        "the cause must not leak: {error}"
    );
    assert_eq!(
        rig.stored_access().await,
        "stale-access",
        "the failed rotation never overwrites the stored credential"
    );
}

/// Another writer commits just as the first read returns its snapshot.
struct SnapshotStore {
    inner: InMemoryCredentialStore,
    first: Mutex<Option<Credential>>,
}

impl CredentialStore for SnapshotStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        let first = self
            .first
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        match first {
            Some(value) => Box::pin(async move { Ok(Some(value)) }),
            None => self.inner.read(provider_id),
        }
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        self.inner.list()
    }

    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        f: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.inner.mutate(provider_id, f)
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        self.inner.delete(provider_id)
    }
}

/// Deletion before the locked recheck leaves no credential, no
/// resolution, and no exchange.
async fn oauth_rotation_deletion_leaves_none() {
    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::{Exchange, NOW};

    let store: Arc<dyn CredentialStore> = Arc::new(SnapshotStore {
        inner: InMemoryCredentialStore::new(),
        first: Mutex::new(Some(Credential::OAuth(
            oauth_rotation_support::oauth_credential("old", "grant", NOW),
        ))),
    });
    let rig = Rig::with_store(vec![Exchange::Rotate], Arc::clone(&store));
    let result = rig
        .resolve()
        .await
        .unwrap_or_else(|error| panic!("deletion case: {error}"));
    assert!(
        result.is_none(),
        "a deleted credential resolves as not configured"
    );
    assert_eq!(rig.scripted.count(), 0, "no exchange after deletion");
    assert!(
        store
            .read("rotating")
            .await
            .unwrap_or_else(|error| panic!("read: {error}"))
            .is_none(),
        "no resurrection: the refresh must not write back the deleted entry"
    );
}

#[tokio::test]
async fn oauth_check_does_not_rotate_a_concurrent_login() {
    use oauth_rotation_rig::{PROVIDER, Rig};
    use oauth_rotation_support::{NOW, oauth_provider_with_env_key};

    let rig = Rig::with_store(
        vec![],
        Arc::new(SnapshotStore {
            inner: InMemoryCredentialStore::new(),
            first: Mutex::new(Some(Credential::ApiKey(ApiKeyCredential {
                key: Some("old".into()),
                env: None,
            }))),
        }),
    );
    rig.seed(NOW).await;
    oauth_provider_with_env_key(PROVIDER, rig.scripted.handler()).set(&rig.models);
    let check = rig.models.check_auth(PROVIDER).await.unwrap().unwrap();
    assert_eq!(check.source.as_deref(), Some("stored"));
    assert_eq!(rig.scripted.count(), 0);
    assert_eq!(rig.stored_access().await, "stale-access");
}

/// A store decorator whose `modify` waits before the inner lock: a
/// cancelled caller is guaranteed to cancel before the mutation runs.
struct SlowLockStore {
    inner: InMemoryCredentialStore,
    queued: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl CredentialStore for SlowLockStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.inner.read(provider_id)
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        self.inner.list()
    }

    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        f: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            self.queued.notify_one();
            self.release.notified().await;
            self.inner.mutate(provider_id, f).await
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        self.inner.delete(provider_id)
    }
}

/// Cancellation before the mutation writes nothing: no exchange, no
/// store change.
async fn oauth_rotation_cancel_before_mutation() {
    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::{Exchange, NOW};

    let queued = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let inner = InMemoryCredentialStore::new();
    inner
        .modify(
            "rotating",
            Box::new(|_| {
                Box::pin(async {
                    Ok(Some(Credential::OAuth(
                        oauth_rotation_support::oauth_credential("stale-access", "r", NOW),
                    )))
                })
            }),
        )
        .await
        .unwrap_or_else(|e| panic!("seed: {e}"));
    let store = Arc::new(ovo_ai::auth::RuntimeCredentials::new(Box::new(
        SlowLockStore {
            inner,
            queued: Arc::clone(&queued),
            release: Arc::clone(&release),
        },
    )));
    let rig = Rig::with_store(
        vec![Exchange::Rotate],
        Arc::<ovo_ai::auth::RuntimeCredentials>::clone(&store),
    );
    let cancel = CancellationToken::new();
    let pending = {
        let models = Arc::clone(&rig.models);
        let caller = cancel.clone();
        tokio::spawn(async move {
            models
                .get_auth(
                    ProviderOrModel::Id("rotating"),
                    &AuthResolutionOverrides {
                        signal: Some(caller),
                        ..AuthResolutionOverrides::default()
                    },
                )
                .await
        })
    };
    queued.notified().await;
    cancel.cancel();
    let outcome = pending
        .await
        .unwrap_or_else(|join_error| panic!("cancelled task join: {join_error}"));
    assert!(outcome.is_err(), "the cancelled resolution errors");
    release.notify_one();
    store
        .settled()
        .await
        .unwrap_or_else(|e| panic!("drain: {e}"));
    assert_eq!(
        rig.scripted.count(),
        0,
        "cancel before mutation: no exchange"
    );
    assert_eq!(
        rig.stored_access().await,
        "stale-access",
        "cancel before mutation writes nothing"
    );
}

/// Cancellation after dispatch: the exchange finishes and persists
/// exactly once; the repeat uses the persisted rotation without a new
/// exchange.
async fn oauth_rotation_cancel_after_dispatch() {
    use oauth_rotation_rig::{Rig, resolved_access};
    use oauth_rotation_support::{Exchange, NOW};

    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let store = Arc::new(ovo_ai::auth::RuntimeCredentials::new(Box::new(
        InMemoryCredentialStore::new(),
    )));
    let rig = Rig::with_store(
        vec![Exchange::Gated {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }],
        Arc::<ovo_ai::auth::RuntimeCredentials>::clone(&store),
    );
    rig.seed(NOW).await;
    let cancel = CancellationToken::new();
    let pending = {
        let models = Arc::clone(&rig.models);
        let caller = cancel.clone();
        tokio::spawn(async move {
            models
                .get_auth(
                    ProviderOrModel::Id("rotating"),
                    &AuthResolutionOverrides {
                        signal: Some(caller),
                        ..AuthResolutionOverrides::default()
                    },
                )
                .await
        })
    };
    // The entry announcement proves the exchange is in flight;
    // cancel the caller while it is provably blocked, then release it.
    entered.notified().await;
    cancel.cancel();
    release.notify_one();
    let outcome = pending
        .await
        .unwrap_or_else(|join_error| panic!("late task join: {join_error}"));
    assert!(outcome.is_err(), "the cancelled caller still errors");
    store
        .settled()
        .await
        .unwrap_or_else(|e| panic!("drain: {e}"));
    assert_eq!(
        rig.scripted.count(),
        1,
        "cancel after dispatch: one exchange"
    );
    assert_eq!(
        rig.stored_access().await,
        "rotated-access",
        "the dispatched exchange persists independent of the requester"
    );
    // Repeat after success: the persisted post-rotation state is fresh,
    // so no further exchange happens.
    let repeat = rig
        .resolve()
        .await
        .unwrap_or_else(|error| panic!("repeat: {error}"));
    assert_eq!(
        resolved_access(repeat).as_deref(),
        Some("rotated-access"),
        "the repeat resolves the persisted rotation"
    );
    assert_eq!(
        rig.scripted.count(),
        1,
        "the repeat does not exchange again"
    );
}

/// `check_auth` never refreshes.
async fn oauth_rotation_check_auth_never_refreshes() {
    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::NOW;

    let rig = Rig::new(Vec::new());
    rig.seed(NOW).await;
    let check = rig
        .models
        .check_auth("rotating")
        .await
        .unwrap_or_else(|error| panic!("check: {error}"))
        .unwrap_or_else(|| panic!("check present"));
    assert_eq!(check.kind.as_str(), "oauth", "check kind");
    assert_eq!(rig.scripted.count(), 0, "check_auth performs no exchange");
}

/// An explicit minimum rechecks after rotation; the implicit window
/// does not.
async fn oauth_rotation_explicit_minimum_rechecks() {
    use oauth_rotation_rig::{Rig, resolved_access};
    use oauth_rotation_support::{Exchange, NOW};

    let rig = Rig::new(vec![Exchange::RotateTooSoon]);
    rig.seed(NOW).await;
    let error = match rig
        .models
        .get_auth(
            ProviderOrModel::Id("rotating"),
            &AuthResolutionOverrides {
                min_oauth_validity_ms: Some(3_600_000),
                ..AuthResolutionOverrides::default()
            },
        )
        .await
    {
        Err(error) => error,
        Ok(result) => panic!("the too-soon rotation must be rejected, got {result:?}"),
    };
    assert_eq!(error.code, ModelsErrorCode::Oauth, "error code");
    assert_eq!(
        error.to_string(),
        "OAuth refresh returned a token that expires too soon for rotating",
        "too-soon text"
    );
    assert_eq!(
        rig.scripted.count(),
        1,
        "one exchange happened before the recheck"
    );

    // The same rotation satisfies the implicit window: without an
    // explicit minimum the resolution accepts it.
    let implicit = Rig::new(vec![Exchange::RotateTooSoon]);
    implicit.seed(NOW).await;
    let result = implicit
        .resolve()
        .await
        .unwrap_or_else(|implicit_error| panic!("implicit window: {implicit_error}"));
    assert_eq!(
        resolved_access(result).as_deref(),
        Some("rotated-access"),
        "the implicit window does not recheck the rotated expiry"
    );
}

/// Credential-mode model refresh rotates only at true expiry, and the
/// network phase sees the post-rotation credential.
async fn oauth_rotation_model_refresh_expiry_only() {
    use std::sync::Mutex;

    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::{Exchange, NOW, access_of, oauth_provider};

    let rig = Rig::new(vec![Exchange::Rotate]);
    // Inside the five-minute window but not expired: the catalog
    // refresh uses the token as-is.
    rig.seed(NOW + 60_000.0).await;
    let seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let mut provider = oauth_provider("rotating", rig.scripted.handler());
    {
        let seen_entries = Arc::clone(&seen);
        provider.refresh = Some(Arc::new(move |context| {
            let entries = Arc::clone(&seen_entries);
            Box::pin(async move {
                if context.allow_network {
                    entries
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(
                            context
                                .credential
                                .as_ref()
                                .map(|credential| match credential {
                                    Credential::OAuth(oauth) => access_of(oauth),
                                    Credential::ApiKey(_) => String::from("api-key"),
                                    _ => String::from("other"),
                                }),
                        );
                }
                Ok(())
            })
        }));
    }
    rig.models.set_provider(Arc::new(provider));
    let first_snapshot = rig.models.refresh(ModelsRefreshOptions::default()).await;
    assert!(
        first_snapshot.errors.is_empty(),
        "{:?}",
        first_snapshot.errors
    );
    assert_eq!(rig.scripted.count(), 0, "no rotation before true expiry");
    assert_eq!(
        *seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![Some(String::from("stale-access"))],
        "the catalog phase receives the unexpired credential"
    );
    // Past expiry: rotation happens under the lock and the network
    // phase sees the rotated credential.
    rig.seed(NOW - 1.0).await;
    let second_snapshot = rig.models.refresh(ModelsRefreshOptions::default()).await;
    assert!(
        second_snapshot.errors.is_empty(),
        "{:?}",
        second_snapshot.errors
    );
    assert_eq!(rig.scripted.count(), 1, "one rotation at true expiry");
    assert_eq!(
        *seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![
            Some(String::from("stale-access")),
            Some(String::from("rotated-access")),
        ],
        "the second catalog phase receives the rotated credential"
    );
}

/// The fifteen-second exchange timeout: the provider-facing signal
/// cancels the exchange and the resolution fails. Paused time on a
/// dedicated thread runtime keeps this fast and deterministic.
fn oauth_rotation_exchange_timeout() {
    use oauth_rotation_support::{
        Exchange, NOW, ScriptedRefresh, frozen_clock, oauth_credential, oauth_provider,
    };

    let outcome = std::thread::spawn(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap_or_else(|error| panic!("paused runtime: {error}"));
        runtime.block_on(async {
            let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
            let mut options = CreateModelsOptions::default();
            options.credentials = Some(Arc::clone(&store));
            options.clock = Some(frozen_clock());
            let models = create_models(options);
            let scripted = ScriptedRefresh::new(vec![Exchange::UntilCancelled]);
            oauth_provider("rotating", scripted.handler()).set(&models);
            store
                .modify(
                    "rotating",
                    Box::new(move |_current| {
                        Box::pin(async move {
                            Ok(Some(Credential::OAuth(oauth_credential(
                                "stale-access",
                                "stale-refresh",
                                NOW,
                            ))))
                        })
                    }),
                )
                .await
                .unwrap_or_else(|error| panic!("seed: {error}"));
            let started = std::time::Instant::now();
            let resolution = match models
                .get_auth(
                    ProviderOrModel::Id("rotating"),
                    &AuthResolutionOverrides::default(),
                )
                .await
            {
                Err(resolution_error) => resolution_error,
                Ok(result) => panic!("the timed-out exchange must surface, got {result:?}"),
            };
            (resolution.to_string(), scripted.count(), started.elapsed())
        })
    })
    .join()
    .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    assert_eq!(
        outcome.0, "OAuth refresh failed for rotating",
        "timeout text"
    );
    assert_eq!(outcome.1, 1, "the exchange was entered once");
    assert!(
        outcome.2 < std::time::Duration::from_secs(5),
        "paused time keeps the 15s timeout fast: {:?}",
        outcome.2
    );
}

struct FailingModifyStore {
    inner: InMemoryCredentialStore,
    forged: bool,
}
impl CredentialStore for FailingModifyStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.inner.read(provider_id)
    }
    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        self.inner.list()
    }
    fn mutate<'a>(
        &'a self,
        _provider_id: &'a str,
        _f: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async {
            let marker = format!("disk-detail-with-secret-shape-{}", std::process::id());
            if self.forged {
                Err(AuthError::models(ModelsErrorCode::Oauth, marker))
            } else {
                Err(AuthError::Io(std::io::Error::other(marker)))
            }
        })
    }
    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        if self.forged {
            return Box::pin(async {
                Err(AuthError::models(
                    ModelsErrorCode::Oauth,
                    "disk-detail-with-secret-shape",
                ))
            });
        }
        self.inner.delete(provider_id)
    }
}

/// A store whose `modify` fails surfaces `Auth`, with the cause
/// dropped like upstream's OAuth-path wrapping.
async fn oauth_rotation_store_errors_are_auth() {
    use oauth_rotation_support::{
        Exchange, NOW, ScriptedRefresh, frozen_clock, oauth_credential, oauth_provider,
    };

    for forged in [false, true] {
        let inner = InMemoryCredentialStore::new();
        inner
            .modify(
                "rotating",
                Box::new(move |_current| {
                    Box::pin(async move {
                        Ok(Some(Credential::OAuth(oauth_credential(
                            "stale-access",
                            "stale-refresh",
                            NOW,
                        ))))
                    })
                }),
            )
            .await
            .unwrap_or_else(|error| panic!("seed: {error}"));
        let store: Arc<dyn CredentialStore> = Arc::new(FailingModifyStore { inner, forged });
        let mut options = CreateModelsOptions::default();
        options.credentials = Some(Arc::clone(&store));
        options.clock = Some(frozen_clock());
        let models = create_models(options);
        let scripted = ScriptedRefresh::new(vec![Exchange::Rotate]);
        oauth_provider("rotating", scripted.handler()).set(&models);
        let error = match models
            .get_auth(
                ProviderOrModel::Id("rotating"),
                &AuthResolutionOverrides::default(),
            )
            .await
        {
            Err(error) => error,
            Ok(result) => panic!("the store failure must surface, got {result:?}"),
        };
        let check_failure = |failure: ModelsError| {
            assert_eq!(
                failure.code,
                ModelsErrorCode::Auth,
                "store failures are auth"
            );
            assert_eq!(
                failure.to_string(),
                "Credential store modify failed for rotating",
                "the wrapped store failure"
            );
            assert!(
                !format!("{failure:?}").contains("disk-detail-with-secret-shape"),
                "private store cause in debug output"
            );
        };
        check_failure(error);
        assert_eq!(scripted.count(), 0, "the exchange never runs");
        if forged {
            let mut provider = oauth_provider("rotating", scripted.handler());
            if let Some(oauth) = provider.auth.oauth.as_mut() {
                oauth.login = Some(Arc::new(|_, _| {
                    Box::pin(async { Ok(oauth_credential("new", "new", NOW)) })
                }));
            }
            provider.set(&models);
            let login_result = models
                .login(
                    "rotating",
                    ovo_ai::models::AuthType::OAuth,
                    Arc::new(NoopAuthInteraction),
                    ovo_ai::auth::types::LoginOptions::default(),
                )
                .await
                .map(|_| ());
            for result in [login_result, models.logout("rotating", None).await] {
                match result {
                    Err(failure) => check_failure(failure),
                    Ok(()) => panic!("store rejection must surface"),
                }
            }
        }
    }
}

/// parity: AI-AUTH-OAUTH — the rotation acceptance: the refresh window
/// boundary, one exchange per stale generation, no resurrection after
/// deletion or cancellation, persistence across repeats, explicit
/// validity minimums, transport limits and the exchange timeout.
#[tokio::test]
async fn oauth_rotation() {
    oauth_rotation_boundary_row(300_000.0, true).await;
    oauth_rotation_boundary_row(300_001.0, false).await;
    oauth_rotation_concurrent_rotate_once().await;
    oauth_rotation_failed_refresh().await;
    oauth_rotation_store_errors_are_auth().await;
    oauth_rotation_deletion_leaves_none().await;
    oauth_rotation_cancel_before_mutation().await;
    oauth_rotation_cancel_after_dispatch().await;
    oauth_rotation_check_auth_never_refreshes().await;
    oauth_rotation_explicit_minimum_rechecks().await;
    oauth_rotation_model_refresh_expiry_only().await;
    oauth_rotation_exchange_timeout();
    codex_exchange_valid().await;
    codex_exchange_body_limits().await;
    codex_exchange_rejections().await;
    codex_exchange_deadline_covers_a_stalled_body().await;
}

/// Build a test JWT carrying `account` as the `ChatGPT` account id.
fn codex_test_jwt(account: &str) -> String {
    use base64::Engine as _;
    let payload = serde_json::json!({
        "https://api.openai.com/auth": {"chatgpt_account_id": account}
    });
    let encode = |part: Vec<u8>| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(part);
    format!(
        "{}.{}.{}",
        encode(br#"{"alg":"none"}"#.to_vec()),
        encode(ovo_ai::json::to_vec(&payload).unwrap_or_else(|error| panic!("payload: {error}"))),
        encode(b"sig".to_vec())
    )
}

fn codex_http() -> Arc<ovo_ai::http::client::HttpClient> {
    Arc::new(ovo_ai::http::client::HttpClient::new(
        ovo_ai::http::client::HttpClientConfig::default(),
    ))
}

/// A server that answers the headers and then stalls the body
/// forever — the lost reply. The exchange deadline must cover the
/// body read: the credential-store lock the caller holds while
/// waiting is only mutually exclusive for a bounded time, so an
/// unbounded read outlives it and a second transaction overlaps the
/// first.
async fn codex_exchange_deadline_covers_a_stalled_body() {
    use oauth_rotation_support::oauth_credential;

    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").unwrap_or_else(|error| panic!("bind: {error}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("addr: {error}"))
        .port();
    std::thread::spawn(move || {
        use std::io::{Read as _, Write as _};
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut request = [0_u8; 2048];
        let mut filled = 0_usize;
        loop {
            let Ok(read) = stream.read(&mut request[filled..]) else {
                return;
            };
            if read == 0 {
                return;
            }
            filled += read;
            if request[..filled].windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let headers = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 1048576\r\n\r\n{}";
        if stream.write_all(headers).is_err() {
            return;
        }
        // The reply never completes: hold the connection without
        // sending the announced body. Reading blocks until the
        // exchange aborts and its connection drops, which ends the
        // server thread.
        let mut drain = [0_u8; 256];
        loop {
            match stream.read(&mut drain) {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
        }
    });

    let token_url = format!("http://127.0.0.1:{port}/oauth/token");
    let signal = CancellationToken::new();
    let canceller = signal.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        canceller.cancel();
    });
    let http = codex_http();
    let credential = oauth_credential("old-access", "old-refresh", 0.0);
    let clock = oauth_rotation_support::frozen_clock();
    let exchange = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &http,
        &credential,
        &signal,
        &token_url,
        &clock,
    );
    let outcome = tokio::time::timeout(std::time::Duration::from_secs(10), exchange).await;
    let result =
        outcome.unwrap_or_else(|_| panic!("a stalled body must not outlive the exchange deadline"));
    assert!(result.is_err(), "the aborted exchange must fail");
}

/// A valid exchange: exact form body, accountId out of the JWT, expiry
/// from `expires_in`.
async fn codex_exchange_valid() {
    use oauth_rotation_support::access_of;
    use oauth_rotation_support::oauth_credential;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let access = codex_test_jwt("acct-transport");
    let body = serde_json::json!({
        "access_token": access,
        "refresh_token": "new-refresh",
        "expires_in": 3600,
    });
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .and(wiremock::matchers::body_string(
            "grant_type=refresh_token&refresh_token=old-refresh&client_id=app_EMoamEEZ73f0CkXaXp7hrann",
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(ovo_ai::json::to_string(&body).unwrap_or_else(|error| panic!("body: {error}"))),
        )
        .expect(1)
        .mount(&server)
        .await;
    let token_url = format!("{}/oauth/token", server.uri());
    let rotated = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_credential("old-access", "old-refresh", 0.0),
        &CancellationToken::new(),
        &token_url,
        &oauth_rotation_support::frozen_clock(),
    )
    .await
    .unwrap_or_else(|error| panic!("valid exchange: {error}"));
    assert_eq!(access_of(&rotated), access, "rotated access token");
    assert_eq!(
        ExposeSecret::expose_secret(&rotated.refresh),
        "new-refresh",
        "rotated refresh token"
    );
    assert_eq!(
        rotated.expires,
        oauth_rotation_support::NOW + 3_600_000.0,
        "expiry uses receipt time"
    );
    assert_eq!(
        rotated.extra.get("accountId").and_then(Value::as_str),
        Some("acct-transport"),
        "the account id comes out of the access token"
    );
    server.verify().await;
}

/// Body size acceptance: exactly 1 MiB parses; one byte over and the
/// empty body reject.
async fn codex_exchange_body_limits() {
    use oauth_rotation_support::access_of;
    use oauth_rotation_support::oauth_credential;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let access = codex_test_jwt("acct-size");
    let base = serde_json::json!({
        "access_token": access,
        "refresh_token": "new-refresh",
        "expires_in": 3600,
    });
    let exact = ovo_ai::json::to_string(&base).unwrap_or_else(|error| panic!("base: {error}"));
    // Pad inside the JSON so the body stays valid at exactly 1 MiB: a
    // trailing whitespace suffix is legal JSON whitespace.
    let padding = 1024 * 1024 - exact.len();
    let exact_body = format!("{exact}{}", " ".repeat(padding));
    assert_eq!(exact_body.len(), 1024 * 1024, "padding math");
    Mock::given(method("POST"))
        .and(path("/exact"))
        .respond_with(ResponseTemplate::new(200).set_body_string(exact_body.clone()))
        .mount(&server)
        .await;
    let exact_url = format!("{}/exact", server.uri());
    let rotated = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_credential("old-access", "old-refresh", 0.0),
        &CancellationToken::new(),
        &exact_url,
        &oauth_rotation_support::frozen_clock(),
    )
    .await
    .unwrap_or_else(|error| panic!("exactly 1 MiB must parse: {error}"));
    assert_eq!(access_of(&rotated), access, "exact-limit parse");

    let over_body = format!("{exact_body} ");
    assert_eq!(over_body.len(), 1024 * 1024 + 1, "over-limit padding math");
    Mock::given(method("POST"))
        .and(path("/over"))
        .respond_with(ResponseTemplate::new(200).set_body_string(over_body))
        .mount(&server)
        .await;
    let over_url = format!("{}/over", server.uri());
    let over = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_credential("old-access", "old-refresh", 0.0),
        &CancellationToken::new(),
        &over_url,
        &oauth_rotation_support::frozen_clock(),
    )
    .await;
    assert!(over.is_err(), "one byte over 1 MiB must reject");

    Mock::given(method("POST"))
        .and(path("/empty"))
        .respond_with(ResponseTemplate::new(200).set_body_string(""))
        .mount(&server)
        .await;
    let empty_url = format!("{}/empty", server.uri());
    let empty = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_credential("old-access", "old-refresh", 0.0),
        &CancellationToken::new(),
        &empty_url,
        &oauth_rotation_support::frozen_clock(),
    )
    .await;
    assert!(empty.is_err(), "the empty body must reject");
}

/// Malformed, missing-field and account-id-less responses fail the
/// exchange; an error status fails before the body is read.
async fn codex_exchange_rejections() {
    use oauth_rotation_support::oauth_credential;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let missing_expires = ovo_ai::json::to_string(&serde_json::json!({
        "access_token": codex_test_jwt("acct-x"),
        "refresh_token": "r",
    }))
    .unwrap_or_else(|error| panic!("missing body: {error}"));
    let no_account = ovo_ai::json::to_string(&serde_json::json!({
        "access_token": "not-a-jwt",
        "refresh_token": "r",
        "expires_in": 3600,
    }))
    .unwrap_or_else(|error| panic!("no-account body: {error}"));
    let access = codex_test_jwt("acct-x");
    for (name, body) in [
        (
            "empty-refresh",
            format!(r#"{{"access_token":"{access}","refresh_token":"","expires_in":3600}}"#),
        ),
        (
            "expired",
            format!(r#"{{"access_token":"{access}","refresh_token":"r","expires_in":0}}"#),
        ),
        ("malformed", "{not json".to_owned()),
        ("missing-expires", missing_expires),
        ("no-account", no_account),
    ] {
        let route = format!("/{name}");
        Mock::given(method("POST"))
            .and(path(route.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(&server)
            .await;
        let url = format!("{}/{name}", server.uri());
        let outcome = ovo_ai::auth::oauth::refresh_access_token_for_url(
            &codex_http(),
            &oauth_credential("old-access", "old-refresh", 0.0),
            &CancellationToken::new(),
            &url,
            &oauth_rotation_support::frozen_clock(),
        )
        .await;
        assert!(outcome.is_err(), "{name} must fail the exchange");
    }
    Mock::given(method("POST"))
        .and(path("/rejected"))
        .respond_with(ResponseTemplate::new(400).set_body_string("{\"error\":\"invalid_grant\"}"))
        .mount(&server)
        .await;
    let rejected_url = format!("{}/rejected", server.uri());
    let rejected = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_credential("old-access", "old-refresh", 0.0),
        &CancellationToken::new(),
        &rejected_url,
        &oauth_rotation_support::frozen_clock(),
    )
    .await;
    assert!(rejected.is_err(), "a rejected grant must fail");
}

#[tokio::test]
async fn oauth_never_forwards_a_redirected_grant() {
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(307).insert_header("location", "/other"))
        .expect(1)
        .mount(&server)
        .await;
    let result = ovo_ai::auth::oauth::refresh_access_token_for_url(
        &codex_http(),
        &oauth_rotation_support::oauth_credential("old", "grant", 0.0),
        &CancellationToken::new(),
        &server.uri(),
        &oauth_rotation_support::frozen_clock(),
    )
    .await;
    assert!(result.is_err());
    server.verify().await;
}

#[tokio::test(start_paused = true)]
async fn oauth_deadline_bounds_an_uncooperative_handler() {
    use oauth_rotation_rig::Rig;
    use oauth_rotation_support::{Exchange, NOW};

    let rig = Rig::new(vec![Exchange::Gated {
        entered: Arc::default(),
        release: Arc::default(),
    }]);
    rig.seed(NOW).await;
    let start = tokio::time::Instant::now();
    let error = tokio::time::timeout(std::time::Duration::from_secs(16), rig.resolve())
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(start.elapsed(), std::time::Duration::from_secs(15));
    assert_eq!(error.code, ModelsErrorCode::Oauth);
    assert_eq!(rig.stored_access().await, "stale-access");
    assert!(
        rig.resolve()
            .await
            .unwrap_err()
            .to_string()
            .contains("log in again")
    );
    assert_eq!(rig.scripted.count(), 1);
}

/// parity: AI-AUTH-OAUTH
struct ScriptedCancelInteraction {
    signal: CancellationToken,
}
impl ovo_ai::auth::types::AuthInteraction for ScriptedCancelInteraction {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }
    fn prompt(
        &self,
        _prompt: ovo_ai::auth::types::AuthPrompt,
    ) -> BoxFuture<'_, Result<String, ModelsError>> {
        Box::pin(async { Err(ModelsError::new(ModelsErrorCode::Auth, "unexpected")) })
    }
    fn notify(&self, _event: ovo_ai::auth::types::AuthEvent) {}
}

fn oauth_provider_with_login(
    id: &str,
    name: &str,
    login: ovo_ai::auth::resolve::OauthLogin,
) -> TestProvider {
    let mut provider = TestProvider::new(id);
    provider.auth = ProviderAuth {
        api_key: None,
        oauth: Some(OAuthAuth {
            name: name.to_owned(),
            is_subscription: true,
            login_label: Some(String::from("Sign in")),
            signed_in_label: Some(String::from("Connected")),
            login: Some(login),
            to_auth: Arc::new(|cred| {
                let access = cred.access.clone();
                Box::pin(async move {
                    Ok(ModelAuth {
                        api_key: Some(access),
                        ..ModelAuth::default()
                    })
                })
            }),
            refresh: failing_refresh(),
        }),
    };
    provider
}

#[tokio::test]
async fn oauth_interaction() {
    use ovo_ai::auth::types::LoginOptions;
    use ovo_ai::models::AuthType;

    let store = Arc::new(InMemoryCredentialStore::new());
    let mut options = CreateModelsOptions::default();
    let credentials: Arc<dyn CredentialStore> = Arc::<InMemoryCredentialStore>::clone(&store);
    options.credentials = Some(credentials);
    let models = create_models(options);

    let entered = Arc::new(tokio::sync::Notify::new());
    let entered_cb = Arc::clone(&entered);
    oauth_provider_with_login(
        "oauth-int",
        "Interactive OAuth",
        Arc::new(move |interaction, _opts| {
            let entered_cb = Arc::clone(&entered_cb);
            Box::pin(async move {
                entered_cb.notify_one();
                interaction.signal().cancelled().await;
                Ok(OAuthCredential {
                    access: "should-not-commit".into(),
                    refresh: "should-not-commit".into(),
                    expires: 1000.0,
                    extra: Map::new(),
                    key_order: Vec::new(),
                })
            })
        }),
    )
    .set(&models);

    // Unsupported login kind fails without writes.
    let err = models
        .login(
            "oauth-int",
            AuthType::ApiKey,
            Arc::new(ScriptedCancelInteraction {
                signal: CancellationToken::new(),
            }),
            LoginOptions::default(),
        )
        .await
        .expect_err("api_key login unsupported");
    assert_eq!(err.code, ModelsErrorCode::Auth);
    assert!(store.read("oauth-int").await.unwrap().is_none());

    // Abort during login commits zero writes.
    let signal = CancellationToken::new();
    let cancel_signal = signal.clone();
    let login_task = tokio::spawn({
        let models = Arc::clone(&models);
        async move {
            models
                .login(
                    "oauth-int",
                    AuthType::OAuth,
                    Arc::new(ScriptedCancelInteraction { signal }),
                    LoginOptions::default(),
                )
                .await
        }
    });
    entered.notified().await;
    cancel_signal.cancel();
    let abort_err = login_task.await.unwrap().expect_err("abort must fail");
    assert_eq!(abort_err.code, ModelsErrorCode::Auth);
    assert!(store.read("oauth-int").await.unwrap().is_none());

    // Successful login commits once and logout removes it.
    let mut ok_provider = TestProvider::new("oauth-ok");
    ok_provider.auth = ProviderAuth {
        api_key: None,
        oauth: Some(OAuthAuth {
            name: String::from("OK OAuth"),
            is_subscription: false,
            login_label: None,
            signed_in_label: None,
            login: Some(Arc::new(|_, _| {
                Box::pin(async {
                    Ok(OAuthCredential {
                        access: "ok-access".into(),
                        refresh: "ok-refresh".into(),
                        expires: 9_000_000_000_000.0,
                        extra: Map::new(),
                        key_order: Vec::new(),
                    })
                })
            })),
            to_auth: Arc::new(|cred| {
                let access = cred.access.clone();
                Box::pin(async move {
                    Ok(ModelAuth {
                        api_key: Some(access),
                        ..ModelAuth::default()
                    })
                })
            }),
            refresh: failing_refresh(),
        }),
    };
    ok_provider.set(&models);
    let saved = models
        .login(
            "oauth-ok",
            AuthType::OAuth,
            Arc::new(ScriptedCancelInteraction {
                signal: CancellationToken::new(),
            }),
            LoginOptions::default(),
        )
        .await
        .expect("login succeeds");
    assert_eq!(saved.type_tag(), "oauth");
    assert_eq!(models.list_credentials().await.unwrap().len(), 1);
    models.logout("oauth-ok", None).await.unwrap();
    assert!(store.read("oauth-ok").await.unwrap().is_none());
}

struct GatedCommitStore {
    inner: InMemoryCredentialStore,
    gate_before_run: bool,
    fail_write: bool,
    reached: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl CredentialStore for GatedCommitStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.inner.read(provider_id)
    }
    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        self.inner.list()
    }
    fn mutate<'a>(
        &'a self,
        provider_id: &'a str,
        mutation: ovo_ai::auth::store::CredentialMutation,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        let provider = provider_id.to_owned();
        Box::pin(async move {
            if self.gate_before_run {
                self.reached.notify_one();
                self.release.notified().await;
            }
            let existing = self.inner.read(&provider).await?;
            let next = mutation
                .run(existing, |_| {
                    Err(AuthError::Io(std::io::Error::other("unexpected rotation")))
                })
                .await?;
            if !self.gate_before_run {
                self.reached.notify_one();
                self.release.notified().await;
            }
            if self.fail_write {
                return Err(AuthError::Io(std::io::Error::other(
                    "simulated disk failure",
                )));
            }
            if let Some(value) = next.clone() {
                self.inner
                    .modify(
                        &provider,
                        Box::new(move |_| Box::pin(async move { Ok(Some(value)) })),
                    )
                    .await?;
            }
            Ok(next)
        })
    }
    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        self.inner.delete(provider_id)
    }
}

fn gated_oauth_models(
    gate_before_run: bool,
    fail_write: bool,
) -> (
    Arc<Models>,
    Arc<GatedCommitStore>,
    Arc<tokio::sync::Notify>,
    Arc<tokio::sync::Notify>,
) {
    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let store = Arc::new(GatedCommitStore {
        inner: InMemoryCredentialStore::new(),
        gate_before_run,
        fail_write,
        reached: Arc::clone(&reached),
        release: Arc::clone(&release),
    });
    let mut options = CreateModelsOptions::default();
    let credentials: Arc<dyn CredentialStore> = Arc::<GatedCommitStore>::clone(&store);
    options.credentials = Some(credentials);
    let models = create_models(options);
    oauth_provider_with_login(
        "oauth-gated",
        "Gated OAuth",
        Arc::new(|_, _| {
            Box::pin(async {
                Ok(OAuthCredential {
                    access: "single-use-access".into(),
                    refresh: "single-use-refresh".into(),
                    expires: 9_000_000_000_000.0,
                    extra: Map::new(),
                    key_order: Vec::new(),
                })
            })
        }),
    )
    .set(&models);
    (models, store, reached, release)
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_commit_cancel_race() {
    use ovo_ai::auth::types::LoginOptions;
    use ovo_ai::models::AuthType;

    // Case A: cancel after commit started waits for write and returns Ok.
    let (models, store, reached, release) = gated_oauth_models(false, false);
    let signal = CancellationToken::new();
    let cancel = signal.clone();
    let task = tokio::spawn(async move {
        models
            .login(
                "oauth-gated",
                AuthType::OAuth,
                Arc::new(ScriptedCancelInteraction { signal }),
                LoginOptions::default(),
            )
            .await
    });
    reached.notified().await;
    cancel.cancel();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    release.notify_one();
    let saved = task
        .await
        .unwrap()
        .expect("started commit must finish instead of aborting");
    assert_eq!(saved.type_tag(), "oauth");
    assert_eq!(
        store.read("oauth-gated").await.unwrap(),
        Some(saved),
        "started commit must persist single-use credential"
    );

    // Case B: cancel after commit started surfaces write failure, not abort.
    let (models_b, _store_b, reached_b, release_b) = gated_oauth_models(false, true);
    let signal_b = CancellationToken::new();
    let cancel_b = signal_b.clone();
    let task_b = tokio::spawn(async move {
        models_b
            .login(
                "oauth-gated",
                AuthType::OAuth,
                Arc::new(ScriptedCancelInteraction { signal: signal_b }),
                LoginOptions::default(),
            )
            .await
    });
    reached_b.notified().await;
    cancel_b.cancel();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    release_b.notify_one();
    let err_b = task_b.await.unwrap().expect_err("write failure must fail");
    assert_eq!(err_b.code, ModelsErrorCode::Auth);
    assert_eq!(
        err_b.to_string(),
        "Credential store modify failed for oauth-gated"
    );

    // Case C: cancel before ModifyFn runs aborts with zero writes.
    let (models_c, store_c, reached_c, release_c) = gated_oauth_models(true, false);
    let signal_c = CancellationToken::new();
    let cancel_c = signal_c.clone();
    let task_c = tokio::spawn(async move {
        models_c
            .login(
                "oauth-gated",
                AuthType::OAuth,
                Arc::new(ScriptedCancelInteraction { signal: signal_c }),
                LoginOptions::default(),
            )
            .await
    });
    reached_c.notified().await;
    cancel_c.cancel();
    let err_c = tokio::time::timeout(std::time::Duration::from_secs(2), task_c)
        .await
        .expect("cancel before commit starts must return promptly")
        .unwrap()
        .expect_err("pre-commit cancel must abort");
    assert_eq!(err_c.to_string(), "This operation was aborted");
    release_c.notify_one();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert!(store_c.read("oauth-gated").await.unwrap().is_none());
}
