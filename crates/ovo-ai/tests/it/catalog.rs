//! `AI-CATALOG-EMBED`: the embedded catalog against pi's built-in getters.

use ovo_ai::catalog;
use ovo_ai::provider::{ModelType, model_ids};
use ovo_ai::types::model::AnyModel;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value};

const CATALOG_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/catalog");

fn vectors() -> Vec<Value> {
    vector_cases("vectors/ai/catalog.json")
}

fn ids(models: &[AnyModel]) -> Vec<Value> {
    models
        .iter()
        .map(|model| Value::from(model_ids(model).1))
        .collect()
}

/// parity: AI-CATALOG-EMBED
#[test]
fn catalog_model_order_matches_upstream() {
    let cases = vectors();
    assert_eq!(cases.len(), catalog::providers().count(), "provider count");
    for case in &cases {
        let provider = case["provider"].as_str().unwrap_or_default();
        for (kind, field) in [
            (ModelType::Chat, "chat"),
            (ModelType::Image, "image"),
            (ModelType::Classifier, "classifier"),
        ] {
            let models =
                catalog::models(provider, kind).unwrap_or_else(|e| panic!("{provider}: {e}"));
            assert_eq!(
                Value::Array(ids(&models)),
                case[field],
                "{provider}: {field} ids"
            );
        }
    }
}

/// Every embedded model reads without losing or adding fields.
#[test]
fn catalog_models_round_trip() {
    for provider in catalog::providers() {
        let text = std::fs::read_to_string(format!("{CATALOG_DIR}/{provider}.json"))
            .unwrap_or_else(|e| panic!("{provider}: {e}"));
        let groups: Map<String, Value> =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{provider}: {e}"));
        let raw: Vec<&Value> = groups
            .values()
            .filter_map(Value::as_object)
            .flat_map(Map::values)
            .collect();
        let models = catalog::all_models(provider).unwrap_or_else(|e| panic!("{provider}: {e}"));
        assert_eq!(models.len(), raw.len(), "{provider}: model count");
        for model in &models {
            let id = model_ids(model).1;
            let written = serde_json::to_value(model).unwrap_or_default();
            // Ids are unique per type; the last entry of a repeated id wins.
            let original = raw
                .iter()
                .rev()
                .find(|value| value["id"] == id && value["type"] == written["type"])
                .unwrap_or_else(|| panic!("{provider}/{id}: not in the catalog file"));
            assert!(
                js_value_eq(&written, original),
                "{provider}/{id}\n  read: {written}\n  file: {original}"
            );
        }
    }
}

/// The embedded catalogs are exactly the files `sync-catalog.ts` maintains.
#[test]
fn catalog_embeds_every_synced_file() {
    let mut files: Vec<String> = std::fs::read_dir(CATALOG_DIR)
        .unwrap_or_else(|e| panic!("{CATALOG_DIR}: {e}"))
        .filter_map(Result::ok)
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|name| name.strip_suffix(".json"))
                .map(str::to_owned)
        })
        .collect();
    files.sort();
    let embedded: Vec<String> = catalog::providers().map(str::to_owned).collect();
    assert_eq!(embedded, files);
    let pin = std::fs::read_to_string(format!("{CATALOG_DIR}/PIN")).unwrap_or_default();
    assert_eq!(catalog::PIN, pin.trim());
    assert!(catalog::models("unknown", ModelType::Chat).is_err());
}

#[cfg(feature = "http")]
mod remote {
    use std::sync::{Arc, Mutex};

    use ovo_ai::auth::env::MapEnv;
    use ovo_ai::auth::resolve::AuthClock;
    use ovo_ai::auth::types::{ApiKeyCredential, Credential};
    use ovo_ai::catalog::{
        REMOTE_CATALOG_REFRESH_INTERVAL_MS, RemoteCatalogOptions, generated_at_ms, openrouter_cost,
        personalize_openrouter_catalog, with_personalized_catalog, with_remote_catalog,
    };
    use ovo_ai::http::client::{DEFAULT_GET_MAX_BYTES, HttpClient, HttpClientConfig};
    use ovo_ai::models::{
        CreateModelsOptions, InMemoryModelsStore, Models, ModelsRefreshOptions, ModelsStore,
        create_models,
    };
    use ovo_ai::provider::{ModelType, Provider};
    use ovo_ai::providers::{openai, openrouter};
    use ovo_ai::types::model::{AnyModel, ModelsStoreEntry};
    use secrecy::SecretString;
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const NEWER_HTTP_DATE: &str = "Fri, 01 Jan 2027 00:00:00 GMT";
    const NEWER_MS: i64 = 1_798_761_600_000;
    const OLDER_HTTP_DATE: &str = "Thu, 01 Jan 2026 00:00:00 GMT";

    fn remote_model_json(base_url: &str, id: &str, extra_headers: Option<Value>) -> Value {
        let mut model = json!({
            "id": id,
            "name": id,
            "api": "openai-responses",
            "provider": "openai",
            "baseUrl": base_url,
            "reasoning": false,
            "input": ["text"],
            "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 128_000,
            "maxTokens": 16_384
        });
        if let Some(headers) = extra_headers {
            model["headers"] = headers;
        }
        model
    }

    fn setup_openai(
        catalog_uri: &str,
        clock_ms: Arc<Mutex<i64>>,
        store: Arc<dyn ModelsStore>,
    ) -> Arc<Models> {
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let base: Arc<dyn Provider> =
            Arc::new(openai(&http).unwrap_or_else(|e| panic!("openai: {e}")));
        let clock: AuthClock = Arc::new(move || {
            #[expect(clippy::cast_precision_loss, reason = "test epoch ms fits f64")]
            {
                *clock_ms
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) as f64
            }
        });
        let mut opts = RemoteCatalogOptions::default();
        opts.base_url = Some(catalog_uri.to_owned());
        opts.local_generated_at = generated_at_ms();
        opts.clock = Some(clock);
        let wrapped = with_remote_catalog(base, &http, opts);
        let mut create = CreateModelsOptions::default();
        create.models_store = Some(store);
        create.env = Some(Arc::new(MapEnv::new([(
            String::from("OPENAI_API_KEY"),
            String::from("synthetic-openai-key"),
        )])));
        let models = create_models(create);
        models.set_provider(wrapped);
        models
    }

    async fn verify_overlay_throttle_and_304() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/providers/openai"))
            .and(header("if-none-match", "\"etag-v1\""))
            .respond_with(ResponseTemplate::new(304))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models/providers/openai"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("last-modified", NEWER_HTTP_DATE)
                    .insert_header("etag", "\"etag-v1\"")
                    .set_body_json(json!([remote_model_json(
                        "https://api.openai.com/v1",
                        "gpt-remote-new",
                        None
                    )])),
            )
            .mount(&server)
            .await;
        let clock_ms = Arc::new(Mutex::new(NEWER_MS + 1_000));
        let store: Arc<dyn ModelsStore> = Arc::new(InMemoryModelsStore::new());
        let models = setup_openai(&server.uri(), Arc::clone(&clock_ms), Arc::clone(&store));

        let first = models.refresh(ModelsRefreshOptions::default()).await;
        assert!(first.errors.is_empty(), "first refresh: {:?}", first.errors);
        assert!(
            models.get_model("openai", "gpt-remote-new").is_some(),
            "remote model overlaid"
        );
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            1,
            "one initial catalog GET"
        );

        // At 4h - 1ms the throttle skips network I/O.
        *clock_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            NEWER_MS + 1_000 + REMOTE_CATALOG_REFRESH_INTERVAL_MS - 1;
        let throttled = models.refresh(ModelsRefreshOptions::default()).await;
        assert!(
            throttled.errors.is_empty(),
            "throttled refresh: {:?}",
            throttled.errors
        );
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            1,
            "throttle skips GET at 4h - 1ms"
        );

        // At exactly 4h it sends If-None-Match and updates checkedAt on 304.
        let at_window = NEWER_MS + 1_000 + REMOTE_CATALOG_REFRESH_INTERVAL_MS;
        *clock_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = at_window;
        let revalidated = models.refresh(ModelsRefreshOptions::default()).await;
        assert!(
            revalidated.errors.is_empty(),
            "revalidated refresh: {:?}",
            revalidated.errors
        );
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            2,
            "revalidation sends conditional GET at 4h"
        );
        let stored = store
            .read("openai", None)
            .await
            .unwrap_or_else(|e| panic!("read: {e}"))
            .unwrap_or_else(|| panic!("stored entry"));
        assert_eq!(stored.checked_at, Some(at_window), "304 updates checkedAt");
        assert_eq!(
            stored.etag.as_deref(),
            Some("\"etag-v1\""),
            "304 preserves etag"
        );
    }

    async fn verify_stale_and_unsafe_preserve_store() {
        let store: Arc<dyn ModelsStore> = Arc::new(InMemoryModelsStore::new());
        let seed = ModelsStoreEntry {
            models: vec![
                serde_json::from_value::<AnyModel>(remote_model_json(
                    "https://api.openai.com/v1",
                    "gpt-cached-good",
                    None,
                ))
                .unwrap_or_else(|e| panic!("seed model: {e}")),
            ],
            checked_at: Some(1),
            last_modified: Some(NEWER_MS),
            etag: Some(String::from("\"etag-seed\"")),
        };
        store
            .write("openai", &seed, None)
            .await
            .unwrap_or_else(|e| panic!("seed: {e}"));

        let responses = [
            ResponseTemplate::new(200)
                .insert_header("last-modified", OLDER_HTTP_DATE)
                .set_body_json(json!([remote_model_json(
                    "https://api.openai.com/v1",
                    "gpt-stale",
                    None
                )])),
            ResponseTemplate::new(401),
            ResponseTemplate::new(403),
            ResponseTemplate::new(404),
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Sat, 02 Jan 2027 00:00:00 GMT")
                .set_body_bytes(vec![b' '; DEFAULT_GET_MAX_BYTES + 1]),
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Sat, 02 Jan 2027 00:00:00 GMT")
                .set_body_json(json!([remote_model_json(
                    "https://evil.example.invalid/v1",
                    "gpt-evil-url",
                    None
                )])),
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Sat, 02 Jan 2027 00:00:00 GMT")
                .set_body_json(json!([remote_model_json(
                    "https://api.openai.com/v1",
                    "gpt-evil-hdr",
                    Some(json!({ "Authorization": "Bearer leak" }))
                )])),
        ];
        for template in responses {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/api/models/providers/openai"))
                .respond_with(template)
                .mount(&server)
                .await;
            let clock = Arc::new(Mutex::new(NEWER_MS + 10));
            let models = setup_openai(&server.uri(), clock, Arc::clone(&store));
            let mut opts = ModelsRefreshOptions::default();
            opts.force = Some(true);
            let _ = models.refresh(opts).await;
            let current = store
                .read("openai", None)
                .await
                .unwrap_or_else(|e| panic!("read: {e}"))
                .unwrap_or_else(|| panic!("entry preserved"));
            assert_eq!(
                current.models.len(),
                1,
                "existing stored entry preserved on stale/error/unsafe response"
            );
            assert_eq!(
                current.models[0].id(),
                "gpt-cached-good",
                "stored model unchanged"
            );
        }
    }

    async fn verify_openrouter_cost_and_personalize() {
        let cost = openrouter_cost(&json!({
            "prompt": "0.0000015",
            "completion": "-1",
            "input_cache_read": "0.0000001",
            "overrides": [
                { "min_prompt_tokens": 200_000, "prompt": "0.000003" },
                { "min_prompt_tokens": 100_000, "prompt": "0.000009", "utc_start": "00:00" }
            ]
        }));
        assert!(
            (cost.input - 1.5).abs() < f64::EPSILON,
            "prompt price converted to $/1M"
        );
        assert!(
            (cost.output - 0.0).abs() < f64::EPSILON,
            "negative price maps to 0"
        );
        assert!(
            (cost.cache_read - 0.1).abs() < f64::EPSILON,
            "cache read price converted to $/1M"
        );
        let tiers = cost.tiers.unwrap_or_default();
        assert_eq!(tiers.len(), 1, "UTC override skipped");
        assert!(
            (tiers[0].input - 3.0).abs() < f64::EPSILON,
            "tier prompt price converted to $/1M"
        );

        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let provider = openrouter(&http).unwrap_or_else(|e| panic!("openrouter: {e}"));
        let full = provider.get_all_models();
        let kept_chat_id = ovo_ai::catalog::models("openrouter", ModelType::Chat)
            .unwrap_or_default()[0]
            .id()
            .to_owned();
        let marker = format!("or-marker-{}", std::process::id());
        let cred = Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from(marker.clone())),
            env: None,
        });

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models/user"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{
                    "id": kept_chat_id,
                    "top_provider": { "context_length": 64_000, "max_completion_tokens": 4_096 },
                    "pricing": { "prompt": "0.000002", "completion": "0.000008" }
                }]
            })))
            .mount(&server)
            .await;
        let filtered = personalize_openrouter_catalog(
            &http,
            full.as_ref().to_vec(),
            Some(&cred),
            Some(&server.uri()),
            &CancellationToken::new(),
        )
        .await
        .unwrap_or_else(|e| panic!("personalize: {e}"));
        let chat: Vec<_> = filtered
            .iter()
            .filter_map(|m| match m {
                AnyModel::Chat(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(chat.len(), 1, "only allowed chat model kept");
        assert_eq!(chat[0].context_window, 64_000, "top_provider context limit");
        assert_eq!(chat[0].max_tokens, 4_096, "top_provider max tokens");
        assert!(
            (chat[0].cost.input - 2.0).abs() < f64::EPSILON,
            "personalized prompt price"
        );

        // 401/403/404 returns catalog unchanged.
        for status in [401, 403, 404] {
            let err_srv = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/models/user"))
                .respond_with(ResponseTemplate::new(status))
                .mount(&err_srv)
                .await;
            let unchanged = personalize_openrouter_catalog(
                &http,
                full.as_ref().to_vec(),
                Some(&cred),
                Some(&err_srv.uri()),
                &CancellationToken::new(),
            )
            .await
            .unwrap_or_else(|e| panic!("fallback {status}: {e}"));
            assert_eq!(
                unchanged.len(),
                full.len(),
                "status {status} keeps catalog unchanged"
            );
        }

        // Non-https error rejects before sending marker; 500 does not echo marker.
        let Err(insecure) = personalize_openrouter_catalog(
            &http,
            full.as_ref().to_vec(),
            Some(&cred),
            Some("http://openrouter.example.invalid/api/v1"),
            &CancellationToken::new(),
        )
        .await
        else {
            panic!("cleartext refused");
        };
        assert!(
            !insecure.to_string().contains(&marker),
            "cleartext error must not echo bearer marker"
        );
    }

    async fn verify_catalog_url_redaction() {
        let marker = format!("cat-url-marker-{}", std::process::id());
        let bad_url = format!("https://acct:{marker}@pi.dev:99999");
        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));

        let mut remote_opts = RemoteCatalogOptions::default();
        remote_opts.base_url = Some(bad_url.clone());
        let opts_dbg = format!("{remote_opts:?}");
        assert!(
            !opts_dbg.contains(&marker),
            "RemoteCatalogOptions Debug leaked URL credential: {opts_dbg}"
        );

        let base: Arc<dyn Provider> =
            Arc::new(openai(&http).unwrap_or_else(|e| panic!("openai: {e}")));
        let wrapped = with_remote_catalog(base, &http, remote_opts);

        let mut m_opts = CreateModelsOptions::default();
        m_opts.env = Some(Arc::new(MapEnv::new([
            (String::from("OPENAI_API_KEY"), String::from("k")),
            (String::from("OPENROUTER_API_KEY"), String::from("k")),
        ])));
        let models = create_models(m_opts);
        models.set_provider(wrapped);

        let mut or_opts = RemoteCatalogOptions::default();
        or_opts.base_url = Some(bad_url);
        let or_base: Arc<dyn Provider> =
            Arc::new(openrouter(&http).unwrap_or_else(|e| panic!("openrouter: {e}")));
        let or_wrapped = with_personalized_catalog(or_base, &http, or_opts);
        models.set_provider(or_wrapped);

        let res = models.refresh(ModelsRefreshOptions::default()).await;
        for id in ["openai", "openrouter"] {
            let msg = res.errors.get(id).map_or_default(ToString::to_string);
            assert!(
                !msg.is_empty() && !msg.contains(&marker),
                "{id} catalog URL error leaked credential: {msg}"
            );
        }
    }

    async fn verify_offline_remote_skips_credential_read() {
        use ovo_ai::auth::store::CredentialStore;
        use ovo_ai::auth::types::{AuthError, CredentialInfo};
        use ovo_ai::models_error::ModelsErrorCode;
        use ovo_ai::provider::BoxFuture;

        struct RejectReadCredStore;
        impl CredentialStore for RejectReadCredStore {
            fn read<'a>(
                &'a self,
                provider_id: &'a str,
            ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
                let message = format!("unexpected credential read for {provider_id}");
                Box::pin(async move { Err(AuthError::models(ModelsErrorCode::Auth, message)) })
            }
            fn list(&self) -> BoxFuture<'_, Result<Vec<CredentialInfo>, AuthError>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn mutate<'a>(
                &'a self,
                _provider_id: &'a str,
                _update: ovo_ai::auth::store::CredentialMutation,
            ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
                Box::pin(async { Ok(None) })
            }
            fn delete<'a>(&'a self, _provider_id: &'a str) -> BoxFuture<'a, Result<(), AuthError>> {
                Box::pin(async { Ok(()) })
            }
        }

        let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
        let base: Arc<dyn Provider> =
            Arc::new(openai(&http).unwrap_or_else(|e| panic!("openai: {e}")));
        let wrapped = with_remote_catalog(base, &http, RemoteCatalogOptions::default());
        let mut opts = CreateModelsOptions::default();
        opts.credentials = Some(Arc::new(RejectReadCredStore));
        let models = create_models(opts);
        models.set_provider(wrapped);
        let mut refresh = ModelsRefreshOptions::default();
        refresh.allow_network = Some(false);
        let res = models.refresh(refresh).await;
        assert!(
            res.errors.is_empty(),
            "offline remote catalog restore must not read credentials: {:?}",
            res.errors
        );
    }

    /// parity: AI-CATALOG-REMOTE
    #[tokio::test]
    async fn catalog_refresh() {
        verify_overlay_throttle_and_304().await;
        verify_stale_and_unsafe_preserve_store().await;
        verify_openrouter_cost_and_personalize().await;
        verify_catalog_url_redaction().await;
        verify_offline_remote_skips_credential_read().await;
    }
}
