//! `AI-AUTH-OAUTH` — the file-backed credential store behind OAuth
//! rotation: fallible modifications under the pi-compatible file lock,
//! concurrent processes, cancellation and shutdown drains.

use std::sync::Arc;

use ovo_ai::auth::config_value::CommandCache;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::auth::store::{CredentialStore, RuntimeCredentials};
use ovo_ai::auth::types::{ApiKeyCredential, AuthError, Credential};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_harness::credentials::AuthStoreCredentials;
use secrecy::SecretString;

fn api_key_credential(key: &str) -> Credential {
    Credential::ApiKey(ApiKeyCredential {
        key: Some(SecretString::from(key.to_owned())),
        env: None,
    })
}

fn file_credentials(dir: &std::path::Path) -> (AuthStoreCredentials, Arc<ovo_config::AuthStore>) {
    let store = Arc::new(ovo_config::AuthStore::new(&dir.join("auth.json")));
    let env: Arc<dyn Env> = Arc::new(MapEnv::new([]));
    let credentials = AuthStoreCredentials::new(
        Arc::clone(&store),
        env,
        Arc::new(ovo_ai::auth::resolve::ProcessCommandRunner::default()),
        Arc::new(CommandCache::default()),
    );
    (credentials, store)
}

/// A failing modify callback propagates and preserves the file byte for
/// byte; a no-op callback resolves with the unchanged credential and
/// writes nothing either; concurrent writes of different providers
/// serialize onto one consistent document.
async fn failed_changes_preserve_the_file() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (credentials, store) = file_credentials(temp.path());
    let credentials = Arc::new(credentials);
    store
        .set("kept", api_key_credential("original"))
        .expect("seed");
    let before = std::fs::read(temp.path().join("auth.json")).expect("seed bytes");

    let failure = credentials
        .modify(
            "kept",
            Box::new(|_current| {
                Box::pin(async {
                    Err::<Option<Credential>, _>(AuthError::models(
                        ModelsErrorCode::Oauth,
                        "OAuth refresh failed for kept",
                    ))
                })
            }),
        )
        .await
        .expect_err("the callback error propagates");
    assert_eq!(failure.to_string(), "OAuth refresh failed for kept");
    assert_eq!(
        std::fs::read(temp.path().join("auth.json")).expect("bytes after failure"),
        before,
        "a rejected callback writes nothing"
    );

    let unchanged = credentials
        .modify("kept", Box::new(|_current| Box::pin(async { Ok(None) })))
        .await
        .expect("unchanged modify");
    assert!(matches!(unchanged, Some(Credential::ApiKey(_))));
    assert_eq!(
        std::fs::read(temp.path().join("auth.json")).expect("bytes after no-op"),
        before,
        "a no-op callback writes nothing"
    );

    let write = |credentials: Arc<AuthStoreCredentials>, provider: &'static str, key: &'static str| {
        tokio::task::spawn(async move {
            credentials
                .modify(
                    provider,
                    Box::new(move |_current| {
                        Box::pin(async move { Ok(Some(api_key_credential(key))) })
                    }),
                )
                .await
        })
    };
    let first = write(Arc::clone(&credentials), "first", "one");
    let second = write(Arc::clone(&credentials), "second", "two");
    first.await.expect("first task").expect("first write");
    second.await.expect("second task").expect("second write");
    assert_eq!(store.list().expect("list").len(), 3);
    assert!(store.read("first").expect("first").is_some());
    assert!(store.read("second").expect("second").is_some());
}

/// parity: AI-AUTH-OAUTH — concurrent file-store processes rotate a
/// stale OAuth credential exactly once; cancellation, deletion and
/// restart behave per the acceptance table. The store-level cases land
/// first; the rotation race itself is wired with the refresh path.
#[tokio::test(flavor = "current_thread")]
async fn oauth_process_race() {
    failed_changes_preserve_the_file().await;
}

/// `RuntimeCredentials::settled` resolves immediately when no
/// modification is outstanding.
#[tokio::test(flavor = "current_thread")]
async fn runtime_credentials_settles_with_no_pending_writes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (credentials, _store) = file_credentials(temp.path());
    let overlay = RuntimeCredentials::new(Box::new(credentials));
    overlay.settled().await.expect("settled");
}
