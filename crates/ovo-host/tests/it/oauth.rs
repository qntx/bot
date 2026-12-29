//! The host brings the HTTP handler and the file-backed credential store together.

use std::path::Path;
use std::sync::Arc;

use ovo_ai::auth::{
    AuthResolutionOverrides, CommandCache, Credential, MapEnv, OAuthAuth, OAuthCredential,
    ProcessCommandRunner, RuntimeCredentials, openai_codex_oauth, system_clock,
};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::{CreateModelsOptions, Models, ProviderOrModel, create_models};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_ai::provider::ProviderAuth;
use ovo_config::AuthStore;
use ovo_harness::credentials::AuthStoreCredentials;
use ovo_testkit::faux::{FauxOptions, faux_provider_with_auth};
use secrecy::ExposeSecret as _;

const ID: &str = "openai-codex";

fn reopen(path: &Path, oauth: OAuthAuth) -> Arc<Models> {
    let store = AuthStoreCredentials::new(
        AuthStore::new(path),
        Arc::new(MapEnv::new([])),
        Arc::new(ProcessCommandRunner::default()),
        Arc::new(CommandCache::default()),
    );
    let mut options = CreateModelsOptions::default();
    options.credentials = Some(Arc::new(RuntimeCredentials::new(Box::new(store))));
    let models = create_models(options);
    let provider = faux_provider_with_auth(
        FauxOptions {
            provider: Some(ID.into()),
            ..FauxOptions::default()
        },
        ProviderAuth {
            api_key: None,
            oauth: Some(oauth),
        },
    )
    .expect("Codex handler");
    models.set_provider(provider.provider);
    models
}

#[tokio::test]
async fn oauth_proxy_setup_failure_keeps_grant_usable() {
    let temp = tempfile::tempdir().expect("auth directory");
    let path = temp.path().join("auth.json");
    let mut config = HttpClientConfig::default();
    config.env = Some(serde_json::Map::from_iter([(
        "HTTPS_PROXY".into(),
        serde_json::json!("invalid://offline"),
    )]));
    let handler = openai_codex_oauth(&Arc::new(HttpClient::new(config)), &system_clock());
    let models = reopen(&path, handler.clone());
    models
        .login(
            ID,
            Credential::OAuth(OAuthCredential {
                access: "before".into(),
                refresh: "original".into(),
                expires: 0.0,
                extra: serde_json::Map::new(),
                key_order: vec![],
            }),
        )
        .await
        .expect("seed login");
    let before = std::fs::read(&path).expect("seed bytes");
    let request = AuthResolutionOverrides::default();
    let error = models
        .get_auth(ProviderOrModel::Id(ID), &request)
        .await
        .expect_err("bad proxy");
    assert_eq!(error.code, ModelsErrorCode::Oauth);
    assert_eq!(error.to_string(), "OAuth refresh failed for openai-codex");
    assert!(std::fs::read(&path).expect("after setup failure") == before);
    drop(models);

    let mut healthy = handler;
    healthy.refresh = Arc::new(|mut current, _| {
        Box::pin(async move {
            assert_eq!(current.refresh.expose_secret(), "original");
            current.refresh = "next".into();
            current.access = "after".into();
            current.expires = 4_102_444_800_000.0;
            Ok(current)
        })
    });
    let restarted = reopen(&path, healthy);
    let resolved = restarted
        .get_auth(ProviderOrModel::Id(ID), &request)
        .await
        .expect("setup failure did not spend the grant")
        .expect("configured");
    assert_eq!(
        resolved.auth.api_key.expect("access").expose_secret(),
        "after"
    );
}
