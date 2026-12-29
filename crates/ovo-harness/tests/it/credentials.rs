//! `AI-AUTH-OAUTH` — locked file transactions, process races and shutdown.

use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;
use ovo_ai::auth::config_value::CommandCache;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::resolve::{
    AuthResolutionOverrides, OAuthAuth, OauthRefresh, ProcessCommandRunner,
};
use ovo_ai::auth::store::{CredentialStore, ModifyFn, RuntimeCredentials};
use ovo_ai::auth::types::{
    ApiKeyCredential, AuthError, Credential, CredentialInfo, ModelAuth, OAuthCredential,
};
use ovo_ai::models::{CreateModelsOptions, Models, ProviderOrModel, create_models};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_config::AuthStore;
use ovo_harness::credentials::AuthStoreCredentials;
use ovo_testkit::faux::{FauxOptions, faux_provider_with_auth};
use secrecy::ExposeSecret as _;
use tokio::io::{AsyncBufReadExt as _, BufReader};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

const ID: &str = "rotating";
const NOW: f64 = 1_800_000_000_000.0;
const CHILD_DIR: &str = "OVO_RACE_DIR";
const EXPECTED: &str = "OVO_RACE_EXPECTED";

fn file_credentials(dir: &Path) -> AuthStoreCredentials {
    AuthStoreCredentials::new(
        Arc::new(AuthStore::new(&dir.join("auth.json"))),
        Arc::new(MapEnv::new([])),
        Arc::new(ProcessCommandRunner::default()),
        Arc::new(CommandCache::default()),
    )
}

fn token(access: &str, remaining: u32) -> OAuthCredential {
    OAuthCredential {
        access: access.to_owned().into(),
        refresh: format!("{access}-refresh").into(),
        expires: NOW + f64::from(remaining),
        extra: serde_json::Map::new(),
        key_order: Vec::new(),
    }
}

fn seed(store: &AuthStore, remaining: u32) {
    let mut original = token("original", remaining);
    original
        .extra
        .insert("future".into(), serde_json::json!({"id":u64::MAX}));
    store.set(ID, Credential::OAuth(original)).unwrap();
}

fn key() -> Credential {
    Credential::ApiKey(ApiKeyCredential {
        key: Some("replacement".into()),
        env: None,
    })
}

async fn failed_changes_preserve_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("auth.json");
    let store = AuthStore::new(&path);
    let credentials = file_credentials(dir.path());
    store.set(ID, key()).unwrap();
    let before = std::fs::read(&path).unwrap();
    let failure = credentials
        .modify(
            ID,
            Box::new(|_| {
                Box::pin(async {
                    Err(AuthError::models(
                        ModelsErrorCode::Oauth,
                        "rejected callback",
                    ))
                })
            }),
        )
        .await
        .unwrap_err();
    assert_eq!(failure.to_string(), "rejected callback");
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let unchanged = credentials
        .modify(ID, Box::new(|_| Box::pin(async { Ok(None) })))
        .await
        .unwrap();
    assert_eq!(unchanged, Some(key()));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let write = |id| credentials.modify(id, Box::new(|_| Box::pin(async { Ok(Some(key())) })));
    let (first, second) = tokio::join!(write("first"), write("second"));
    assert_eq!(first.unwrap(), Some(key()));
    assert_eq!(second.unwrap(), Some(key()));
    for id in [ID, "first", "second"] {
        assert_eq!(store.read(id).unwrap(), Some(key()));
    }
}

fn models(credentials: Arc<RuntimeCredentials>, refresh: OauthRefresh) -> Arc<Models> {
    let mut options = CreateModelsOptions::default();
    options.credentials = Some(credentials);
    options.clock = Some(Arc::new(|| NOW));
    let models = create_models(options);
    let provider = faux_provider_with_auth(
        FauxOptions {
            provider: Some(ID.to_owned()),
            ..FauxOptions::default()
        },
        ovo_ai::provider::ProviderAuth {
            api_key: None,
            oauth: Some(OAuthAuth {
                name: "Test OAuth".to_owned(),
                to_auth: Arc::new(|credential| {
                    let api_key = Some(credential.access.clone());
                    Box::pin(async move {
                        Ok(ModelAuth {
                            api_key,
                            ..ModelAuth::default()
                        })
                    })
                }),
                refresh,
            }),
        },
    )
    .unwrap();
    models.set_provider(provider.provider);
    models
}

// Both children must finish the optimistic read before either can recheck.
// The parent closes stdin to release the barrier, optionally replacing the entry first.
struct ReadBarrier(AuthStoreCredentials);

impl CredentialStore for ReadBarrier {
    fn read<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let current = self.0.read(id).await?;
            tokio::task::spawn_blocking(|| {
                println!("read-ready");
                std::io::stdin().read_line(&mut String::new()).unwrap();
            })
            .await
            .unwrap();
            Ok(current)
        })
    }

    fn list(&self) -> BoxFuture<'_, Result<Vec<CredentialInfo>, AuthError>> {
        self.0.list()
    }
    fn modify<'a>(
        &'a self,
        id: &'a str,
        f: ModifyFn<'a>,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        self.0.modify(id, f)
    }
    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), AuthError>> {
        self.0.delete(id)
    }
}

async fn race_child(dir: &Path) {
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(ReadBarrier(
        file_credentials(dir),
    ))));
    let marker = dir.join("exchanged");
    let models = models(
        Arc::clone(&overlay),
        Arc::new(move |credential, _| {
            let marker = marker.clone();
            Box::pin(async move {
                assert_eq!(credential.refresh.expose_secret(), "original-refresh");
                // The local double accepts each single-use generation exactly once.
                tokio::task::spawn_blocking(move || std::fs::File::create_new(marker))
                    .await
                    .unwrap()
                    .unwrap();
                Ok(token("rotated", 3_600_000))
            })
        }),
    );
    let resolved = models
        .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
        .await
        .unwrap();
    overlay.settled().await.unwrap();
    let access = resolved.and_then(|result| result.auth.api_key);
    assert_eq!(
        access.as_ref().map_or("none", |key| key.expose_secret()),
        std::env::var(EXPECTED).unwrap()
    );
}

async fn waiting_child(dir: &Path, expected: &str) -> Child {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["credentials::oauth_process_race", "--exact", "--nocapture"])
        .env(CHILD_DIR, dir)
        .env(EXPECTED, expected)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.as_mut().unwrap()).lines();
    while let Some(line) = lines.next_line().await.unwrap() {
        if line.ends_with("read-ready") {
            return child;
        }
    }
    panic!("child exited before the read barrier");
}

async fn race_two_processes(remaining: u32, expected: &str) {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let store = AuthStore::new(&dir.join("auth.json"));
    seed(&store, remaining);
    let (mut first, mut second) =
        tokio::join!(waiting_child(dir, expected), waiting_child(dir, expected));
    // Child::wait closes stdin, releasing each child after both reads.
    let (left, right) = tokio::join!(first.wait(), second.wait());
    assert!(left.unwrap().success() && right.unwrap().success());
    assert_eq!(dir.join("exchanged").exists(), expected == "rotated");
    let Some(Credential::OAuth(persisted)) = store.read(ID).unwrap() else {
        panic!("lost credential");
    };
    assert_eq!(persisted.access.expose_secret(), expected);
    assert_eq!(
        persisted.refresh.expose_secret(),
        format!("{expected}-refresh")
    );
    assert_eq!(
        persisted.extra.get("future"),
        Some(&serde_json::json!({"id":u64::MAX}))
    );
    let mut restart = waiting_child(dir, expected).await;
    assert!(restart.wait().await.unwrap().success());
    assert_eq!(dir.join("exchanged").exists(), expected == "rotated");
}

async fn race_replacement(replacement: Option<Credential>, expected: &str) {
    let temp = tempfile::tempdir().unwrap();
    let store = AuthStore::new(&temp.path().join("auth.json"));
    seed(&store, 300_000);
    let mut child = waiting_child(temp.path(), expected).await;
    match &replacement {
        Some(next) => store.set(ID, next.clone()).unwrap(),
        None => store.remove(ID).unwrap(),
    }
    assert!(child.wait().await.unwrap().success());
    assert_eq!(store.read(ID).unwrap(), replacement);
    assert!(!temp.path().join("exchanged").exists());
}

async fn race_drain_after_cancellation() {
    let temp = tempfile::tempdir().unwrap();
    let store = AuthStore::new(&temp.path().join("auth.json"));
    seed(&store, 300_000);
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_credentials(
        temp.path(),
    ))));
    overlay.settled().await.unwrap();
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let refresh: OauthRefresh = {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        Arc::new(move |_, _| {
            entered.notify_one();
            let release = Arc::clone(&release);
            Box::pin(async move {
                release.notified().await;
                Ok(token("rotated", 3_600_000))
            })
        })
    };
    let models = models(Arc::clone(&overlay), refresh);
    let signal = CancellationToken::new();
    let options = AuthResolutionOverrides {
        signal: Some(signal.clone()),
        ..AuthResolutionOverrides::default()
    };
    let request = models.get_auth(ProviderOrModel::Id(ID), &options);
    tokio::pin!(request);
    tokio::select! {
        () = entered.notified() => signal.cancel(),
        result = &mut request => panic!("exchange never entered: {result:?}"),
    }
    assert!(request.await.is_err());
    let drain = overlay.settled();
    tokio::pin!(drain);
    assert!(futures::poll!(&mut drain).is_pending());
    release.notify_one();
    drain.await.unwrap();
    let Some(Credential::OAuth(rotated)) = store.read(ID).unwrap() else {
        panic!("missing rotation");
    };
    assert_eq!(rotated.refresh.expose_secret(), "rotated-refresh");
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_process_race() {
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        race_child(Path::new(&dir)).await;
        return;
    }
    tokio::time::timeout(Duration::from_secs(60), async {
        failed_changes_preserve_the_file().await;
        race_two_processes(300_000, "rotated").await;
        race_two_processes(300_001, "original").await;
        race_replacement(None, "none").await;
        race_replacement(Some(key()), "none").await;
        race_replacement(Some(Credential::OAuth(token("new", 300_001))), "new").await;
        race_drain_after_cancellation().await;
    })
    .await
    .unwrap();
}
