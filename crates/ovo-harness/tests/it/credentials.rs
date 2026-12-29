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
use ovo_ai::auth::store::{CredentialStore, RuntimeCredentials, Transaction};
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
        AuthStore::new(&dir.join("auth.json")),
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
    store
        .set(ID, Credential::OAuth(original))
        .expect("seed OAuth");
}

fn key() -> Credential {
    Credential::ApiKey(ApiKeyCredential {
        key: Some("replacement".into()),
        env: None,
    })
}

async fn failed_changes_preserve_the_file() {
    let dir = tempfile::tempdir().expect("transaction directory");
    let path = dir.path().join("auth.json");
    let store = AuthStore::new(&path);
    let credentials = file_credentials(dir.path());
    store.set(ID, key()).expect("seed API key");
    let before = std::fs::read(&path).expect("seed bytes");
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
        .expect_err("callback rejection");
    assert_eq!(
        failure.to_string(),
        "rejected callback",
        "propagate rejection"
    );
    assert_eq!(
        std::fs::read(&path).expect("after rejection"),
        before,
        "rejection wrote bytes"
    );
    let unchanged = credentials
        .modify(ID, Box::new(|_| Box::pin(async { Ok(None) })))
        .await
        .expect("no-op modify");
    assert_eq!(unchanged, Some(key()), "no-op must return the current key");
    assert_eq!(
        std::fs::read(&path).expect("after no-op"),
        before,
        "no-op wrote bytes"
    );
    let write = |id| credentials.modify(id, Box::new(|_| Box::pin(async { Ok(Some(key())) })));
    let (first, second) = tokio::join!(write("first"), write("second"));
    assert_eq!(first.expect("first write"), Some(key()), "first result");
    assert_eq!(second.expect("second write"), Some(key()), "second result");
    for id in [ID, "first", "second"] {
        assert_eq!(
            store.read(id).expect("stored entry"),
            Some(key()),
            "lost {id}"
        );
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
    .expect("faux provider");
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
                std::io::stdin()
                    .read_line(&mut String::new())
                    .expect("parent release");
            })
            .await
            .expect("read barrier");
            Ok(current)
        })
    }

    fn list(&self) -> BoxFuture<'_, Result<Vec<CredentialInfo>, AuthError>> {
        self.0.list()
    }
    fn transact<'a>(
        &'a self,
        id: &'a str,
        f: Transaction,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        self.0.transact(id, f)
    }
    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), AuthError>> {
        self.0.delete(id)
    }
}

async fn race_child(dir: &Path) {
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(ReadBarrier(
        file_credentials(dir),
    ))));
    let expected = std::env::var(EXPECTED).expect("expected result");
    let lost = matches!(expected.as_str(), "lost" | "pending");
    let marker = dir.join("exchanged");
    let models = models(
        Arc::clone(&overlay),
        Arc::new(move |credential, _| {
            let marker = marker.clone();
            Box::pin(async move {
                assert_eq!(
                    credential.refresh.expose_secret(),
                    "original-refresh",
                    "wrong generation"
                );
                if lost {
                    tokio::task::spawn_blocking(move || {
                        use std::io::Write as _;
                        std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(marker)?
                            .write_all(b"x")
                    })
                    .await
                    .expect("exchange task")
                    .expect("record exchange");
                    return Err(ovo_ai::models_error::ModelsError::new(
                        ModelsErrorCode::Oauth,
                        "private reply",
                    ));
                }
                // The local double accepts each single-use generation exactly once.
                tokio::task::spawn_blocking(move || std::fs::File::create_new(marker))
                    .await
                    .expect("exchange marker task")
                    .expect("generation already exchanged");
                Ok(token("rotated", 3_600_000))
            })
        }),
    );
    let resolved = models
        .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
        .await;
    overlay.settled().await.expect("child drain");
    if lost {
        let error = resolved.expect_err("lost response");
        assert_eq!(
            error.code,
            ModelsErrorCode::Oauth,
            "lost reply classification"
        );
        if expected == "pending" {
            assert_eq!(
                error.to_string(),
                "OAuth refresh outcome unknown for rotating; sign in again",
                "missing recovery action"
            );
        }
        for secret in ["private reply", "original-refresh"] {
            assert!(!format!("{error:?}").contains(secret), "cause escaped");
        }
        return;
    }
    let access = resolved
        .expect("child resolution")
        .and_then(|result| result.auth.api_key);
    assert_eq!(
        access.as_ref().map_or("none", |key| key.expose_secret()),
        expected,
        "child access"
    );
}

async fn waiting_child(dir: &Path, expected: &str) -> Child {
    let mut child = Command::new(std::env::current_exe().expect("test binary"))
        .args(["credentials::oauth_process_race", "--exact", "--nocapture"])
        .env(CHILD_DIR, dir)
        .env(EXPECTED, expected)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn race child");
    let mut lines = BufReader::new(child.stdout.as_mut().expect("child stdout")).lines();
    while let Some(line) = lines.next_line().await.expect("child read barrier") {
        if line.ends_with("read-ready") {
            return child;
        }
    }
    panic!("child exited before the read barrier");
}

async fn race_two_processes(remaining: u32, expected: &str) {
    let temp = tempfile::tempdir().expect("race directory");
    let dir = temp.path();
    let store = AuthStore::new(&dir.join("auth.json"));
    seed(&store, remaining);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(
            dir.join("auth.json"),
            std::fs::Permissions::from_mode(0o644),
        )
        .expect("set initial mode");
    }
    let (mut first, mut second) =
        tokio::join!(waiting_child(dir, expected), waiting_child(dir, expected));
    // Child::wait closes stdin, releasing each child after both reads.
    let (left, right) = tokio::join!(first.wait(), second.wait());
    assert!(
        left.expect("first").success() && right.expect("second").success(),
        "child failed at {remaining} ms"
    );
    assert_eq!(
        dir.join("exchanged").exists(),
        expected == "rotated",
        "exchange at {remaining} ms"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(dir.join("auth.json"))
            .expect("file metadata")
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o777,
            if expected == "rotated" { 0o600 } else { 0o644 },
            "mode after {remaining} ms case"
        );
    }
    let Some(Credential::OAuth(persisted)) = store.read(ID).expect("reread after race") else {
        panic!("lost credential");
    };
    assert_eq!(
        persisted.access.expose_secret(),
        expected,
        "persisted access"
    );
    assert_eq!(
        persisted.refresh.expose_secret(),
        format!("{expected}-refresh"),
        "persisted refresh"
    );
    assert_eq!(
        persisted.extra.get("future"),
        Some(&serde_json::json!({"id":u64::MAX})),
        "lost opaque field"
    );
    let mut restart = waiting_child(dir, expected).await;
    assert!(
        restart.wait().await.expect("restart").success(),
        "restart failed"
    );
    assert_eq!(
        dir.join("exchanged").exists(),
        expected == "rotated",
        "restart must not exchange"
    );
}

async fn race_replacement(replacement: Option<Credential>, expected: &str) {
    let temp = tempfile::tempdir().expect("replacement directory");
    let store = AuthStore::new(&temp.path().join("auth.json"));
    seed(&store, 300_000);
    let mut child = waiting_child(temp.path(), expected).await;
    match &replacement {
        Some(next) => store.set(ID, next.clone()).expect("replace"),
        None => store.remove(ID).expect("delete"),
    }
    assert!(
        child.wait().await.expect("recheck").success(),
        "recheck failed"
    );
    assert_eq!(
        store.read(ID).expect("reread"),
        replacement,
        "replacement overwritten"
    );
    assert!(
        !temp.path().join("exchanged").exists(),
        "rotated replaced credential"
    );
}

async fn race_drain_after_cancellation() {
    let temp = tempfile::tempdir().expect("drain directory");
    let store = AuthStore::new(&temp.path().join("auth.json"));
    seed(&store, 300_000);
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_credentials(
        temp.path(),
    ))));
    overlay.settled().await.expect("empty drain");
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
    assert!(request.await.is_err(), "request ignored cancellation");
    let drain = overlay.settled();
    tokio::pin!(drain);
    assert!(
        futures::poll!(&mut drain).is_pending(),
        "drain returned mid-exchange"
    );
    release.notify_one();
    drain.await.expect("pending drain");
    let Some(Credential::OAuth(rotated)) = store.read(ID).expect("reread after drain") else {
        panic!("missing rotation");
    };
    assert_eq!(
        rotated.refresh.expose_secret(),
        "rotated-refresh",
        "drained rotation"
    );
}

#[tokio::test]
async fn oauth_lost_reply() {
    let temp = tempfile::tempdir().expect("lost reply directory");
    let dir = temp.path();
    let path = dir.join("auth.json");
    let store = AuthStore::new(&path);
    seed(&store, 0);
    let before = std::fs::read(&path).expect("seed bytes");
    let (mut a, mut b) = tokio::join!(waiting_child(dir, "lost"), waiting_child(dir, "lost"));
    let (a, b) = tokio::join!(a.wait(), b.wait());
    assert!(
        a.expect("first").success() && b.expect("second").success(),
        "concurrent loss"
    );
    let mut restarted = waiting_child(dir, "pending").await;
    assert!(
        restarted.wait().await.expect("restart").success(),
        "restart after loss"
    );
    assert_eq!(
        std::fs::read(dir.join("exchanged")).expect("grant uses"),
        b"x",
        "spent grant replayed"
    );
    assert_eq!(
        std::fs::read(&path).expect("after loss"),
        before,
        "uncertain exchange replaced credential"
    );
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_credentials(dir))));
    overlay
        .modify(
            ID,
            Box::new(|current| {
                Box::pin(async move {
                    let Some(Credential::OAuth(mut grant)) = current else {
                        panic!("lost OAuth entry")
                    };
                    grant
                        .extra
                        .insert("label".into(), serde_json::json!("updated"));
                    Ok(Some(Credential::OAuth(grant)))
                })
            }),
        )
        .await
        .expect("edit label");
    let mut edited = waiting_child(dir, "pending").await;
    let status = edited.wait().await.expect("restart after edit");
    assert_eq!(
        std::fs::read(dir.join("exchanged")).expect("grant uses"),
        b"x",
        "metadata edit replayed a spent grant"
    );
    assert!(
        status.success(),
        "missing pending state after metadata edit"
    );
    let recovered = models(
        overlay,
        Arc::new(|current, _| {
            assert_eq!(
                current.refresh.expose_secret(),
                "new-refresh",
                "wrong login"
            );
            Box::pin(async { Ok(token("recovered", 3_600_000)) })
        }),
    );
    recovered
        .login(ID, Credential::OAuth(token("new", 0)))
        .await
        .expect("new login");
    recovered
        .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
        .await
        .expect("login unblocks rotation");
    let mut restart = waiting_child(dir, "recovered").await;
    assert!(
        restart.wait().await.expect("recovered").success(),
        "recovery was not persisted"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn oauth_read_only_preflight() {
    use std::os::unix::fs::PermissionsExt as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let temp = tempfile::tempdir().expect("read-only directory");
    let path = temp.path().join("auth.json");
    seed(&AuthStore::new(&path), 0);
    let before = std::fs::read(&path).expect("seed bytes");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).expect("read-only");
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_credentials(
        temp.path(),
    ))));
    let models = models(
        overlay,
        Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::Relaxed);
            Box::pin(async { Ok(token("rotated", 3_600_000)) })
        }),
    );
    let result = models
        .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
        .await;
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "spent grant on read-only file"
    );
    assert_eq!(
        result.expect_err("unwritable").code,
        ModelsErrorCode::Auth,
        "permission error"
    );
    assert_eq!(
        std::fs::read(&path).expect("unchanged"),
        before,
        "changed bytes"
    );
    assert_eq!(
        std::fs::metadata(&path).expect("mode").permissions().mode() & 0o777,
        0o400,
        "changed mode"
    );
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("restore mode");
    models
        .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
        .await
        .expect("safe retry");
    assert_eq!(calls.load(Ordering::Relaxed), 1, "preflight burned grant");
}

#[tokio::test]
async fn oauth_invalid_callback_expiry() {
    for expires in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let temp = tempfile::tempdir().expect("invalid expiry directory");
        let path = temp.path().join("auth.json");
        let store = AuthStore::new(&path);
        seed(&store, 0);
        let before = std::fs::read(&path).expect("seed bytes");
        let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_credentials(
            temp.path(),
        ))));
        let models = models(
            overlay,
            Arc::new(move |_, _| {
                Box::pin(async move {
                    Ok(OAuthCredential {
                        expires,
                        ..token("bad", 0)
                    })
                })
            }),
        );
        let error = models
            .get_auth(ProviderOrModel::Id(ID), &AuthResolutionOverrides::default())
            .await
            .expect_err("invalid expiry");
        assert_eq!(
            error.code,
            ModelsErrorCode::Oauth,
            "invalid expiry classification"
        );
        assert_eq!(
            error.to_string(),
            "OAuth refresh failed for rotating",
            "uniform error"
        );
        assert_eq!(
            std::fs::read(&path).expect("after refusal"),
            before,
            "invalid expiry persisted"
        );
        assert!(
            store.read(ID).expect("valid document").is_some(),
            "lost entry"
        );
    }
}

#[tokio::test]
async fn oauth_dropped_delete_waiter() {
    dropped_waiter(true).await;
}

#[tokio::test]
async fn oauth_dropped_modify_waiter() {
    dropped_waiter(false).await;
}

async fn dropped_waiter(delete: bool) {
    let temp = tempfile::tempdir().expect("drain directory");
    let store = AuthStore::new(&temp.path().join("auth.json"));
    seed(&store, 0);
    let overlay = RuntimeCredentials::new(Box::new(file_credentials(temp.path())));
    let (entered, ready) = tokio::sync::oneshot::channel();
    let (release, gate) = tokio::sync::oneshot::channel();
    let blocker = file_credentials(temp.path());
    let owner: &dyn CredentialStore = if delete { &blocker } else { &overlay };
    let mut change = owner.modify(
        ID,
        Box::new(move |_| {
            Box::pin(async move {
                entered.send(()).expect("notify");
                gate.await.expect("release");
                Ok(Some(key()))
            })
        }),
    );
    tokio::select! {
        result = ready => result.expect("entered"),
        result = &mut change => panic!("premature result: {result:?}"),
    }
    let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    if delete {
        overlay.set_runtime_api_key(ID, "overlay").await;
        let mut removal = overlay.delete(ID);
        assert!(
            futures::poll!(&mut removal).is_pending(),
            "delete bypassed lock"
        );
    } else {
        let invoked = Arc::clone(&called);
        let mut waiting = overlay.modify(
            ID,
            Box::new(move |_| {
                invoked.store(true, std::sync::atomic::Ordering::SeqCst);
                Box::pin(async { Ok(None) })
            }),
        );
        assert!(
            futures::poll!(&mut waiting).is_pending(),
            "blocked edit bypassed lock"
        );
    }
    drop(change);
    let drain = overlay.settled();
    tokio::pin!(drain);
    let pending = futures::poll!(&mut drain).is_pending();
    release.send(()).expect("release callback");
    assert!(pending, "drain finished before commit");
    drain.await.expect("settled");
    assert!(
        !called.load(std::sync::atomic::Ordering::SeqCst),
        "called a dropped waiter"
    );
    assert!(
        !overlay.has_runtime_api_key(ID).await,
        "detached delete retained override"
    );
    assert_eq!(
        store.read(ID).expect("committed"),
        (!delete).then(key),
        "detached write"
    );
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
