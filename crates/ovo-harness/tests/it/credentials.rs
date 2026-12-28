//! `AI-AUTH-OAUTH` — the file-backed credential store behind OAuth
//! rotation: fallible modifications under the pi-compatible file lock,
//! concurrent processes, cancellation and shutdown drains.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use ovo_ai::auth::config_value::CommandCache;
use ovo_ai::auth::env::{Env, MapEnv};
use ovo_ai::auth::resolve::{OAuthAuth, OauthRefresh};
use ovo_ai::auth::store::{CredentialStore, RuntimeCredentials};
use ovo_ai::auth::types::{ApiKeyCredential, AuthError, Credential, CredentialInfo, ModelAuth};
use ovo_ai::models::{CreateModelsOptions, ProviderOrModel, create_models};
use ovo_ai::models_error::ModelsErrorCode;
use ovo_harness::credentials::AuthStoreCredentials;
use ovo_testkit::faux::{FauxOptions, faux_provider_with_auth};
use secrecy::SecretString;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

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
    assert_eq!(
        failure.to_string(),
        "OAuth refresh failed for kept",
        "the callback error is the modify rejection"
    );
    assert_eq!(
        std::fs::read(temp.path().join("auth.json")).expect("bytes after failure"),
        before,
        "a rejected callback writes nothing"
    );

    let unchanged = credentials
        .modify("kept", Box::new(|_current| Box::pin(async { Ok(None) })))
        .await
        .expect("unchanged modify");
    assert!(
        matches!(unchanged, Some(Credential::ApiKey(_))),
        "a no-op modify resolves with the unchanged credential"
    );
    assert_eq!(
        std::fs::read(temp.path().join("auth.json")).expect("bytes after no-op"),
        before,
        "a no-op callback writes nothing"
    );

    let write =
        |credentials: Arc<AuthStoreCredentials>, provider: &'static str, key: &'static str| {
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
    assert_eq!(store.list().expect("list").len(), 3, "both writes land");
    assert!(
        store.read("first").expect("first").is_some(),
        "first present"
    );
    assert!(
        store.read("second").expect("second").is_some(),
        "second present"
    );
}

// ————— The cross-process rotation race —————

const RACE_PROVIDER: &str = "rotating";
const CHILD_ENV: &str = "OVO_RACE_CHILD";
const CHILD_MODE_ENV: &str = "OVO_RACE_MODE";
const CHILD_DIR_ENV: &str = "OVO_RACE_DIR";
const CHILD_URL_ENV: &str = "OVO_RACE_TOKEN_URL";

/// A test JWT carrying `account` as the `ChatGPT` account id, as the
/// token endpoint's response access token.
fn race_jwt(account: &str) -> String {
    use base64::Engine as _;
    let payload = serde_json::json!({
        "https://api.openai.com/auth": {"chatgpt_account_id": account}
    });
    let encode = |part: Vec<u8>| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(part);
    format!(
        "{}.{}.{}",
        encode(br#"{"alg":"none"}"#.to_vec()),
        encode(ovo_ai::json::to_vec(&payload).expect("payload")),
        encode(b"sig".to_vec())
    )
}

/// The seeded credential: one minute of remaining validity — inside
/// the five-minute refresh window for the real clock the processes
/// run on.
fn race_seed_credential() -> Credential {
    use ovo_ai::auth::types::OAuthCredential;
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_millis() as f64;
    Credential::OAuth(OAuthCredential {
        access: SecretString::from("stale-access".to_owned()),
        refresh: SecretString::from("stale-refresh".to_owned()),
        expires: now_ms + 60_000.0,
        extra: serde_json::Map::new(),
        key_order: Vec::new(),
    })
}

fn to_auth_passthrough() -> ovo_ai::auth::resolve::OauthToAuth {
    Arc::new(|credential| {
        let access = credential.access.clone();
        Box::pin(async move {
            Ok(ModelAuth {
                api_key: Some(access),
                ..ModelAuth::default()
            })
        })
    })
}

fn endpoint_refresh(token_url: &str) -> OauthRefresh {
    let http = Arc::new(ovo_ai::http::client::HttpClient::new(
        ovo_ai::http::client::HttpClientConfig::default(),
    ));
    let token_url = token_url.to_owned();
    Arc::new(move |credential, signal| {
        let http = Arc::clone(&http);
        let token_url = token_url.clone();
        Box::pin(async move {
            ovo_ai::auth::oauth::refresh_access_token_for_url(
                &http,
                &credential,
                &signal,
                &token_url,
            )
            .await
        })
    })
}

/// A faux provider whose only auth is the given OAuth handler.
fn race_models_with(
    credentials: Arc<dyn CredentialStore>,
    refresh: OauthRefresh,
) -> Arc<ovo_ai::models::Models> {
    let mut options = CreateModelsOptions::default();
    options.credentials = Some(credentials);
    let models = create_models(options);
    let provider = faux_provider_with_auth(
        FauxOptions {
            provider: Some(RACE_PROVIDER.to_owned()),
            ..FauxOptions::default()
        },
        ovo_ai::provider::ProviderAuth {
            api_key: None,
            oauth: Some(OAuthAuth {
                name: "Test OAuth".to_owned(),
                to_auth: to_auth_passthrough(),
                refresh,
            }),
        },
    )
    .unwrap_or_else(|error| panic!("faux provider: {error}"));
    models.set_provider(provider.provider);
    models
}

fn race_models(
    credentials: Arc<dyn CredentialStore>,
    token_url: &str,
) -> Arc<ovo_ai::models::Models> {
    race_models_with(credentials, endpoint_refresh(token_url))
}

/// `RuntimeCredentials` takes the boxed trait object; adapt the
/// shared store behind it.
struct SharedStore(Arc<dyn CredentialStore>);

impl CredentialStore for SharedStore {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.0.read(provider_id)
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        self.0.list()
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ovo_ai::auth::store::ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        self.0.modify(provider_id, f)
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        self.0.delete(provider_id)
    }
}

/// The store decorator the deletion child installs: on the first
/// `modify` it signals readiness to the parent and waits for the
/// deletion to land before delegating, so the removal provably lands
/// between the optimistic expiry check and the locked recheck.
struct DeleteInterposer {
    inner: Arc<dyn CredentialStore>,
    dir: std::path::PathBuf,
    fired: std::sync::atomic::AtomicBool,
}

impl CredentialStore for DeleteInterposer {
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

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ovo_ai::auth::store::ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            if !self.fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                std::fs::write(self.dir.join("ready"), b"").expect("ready sentinel");
                let go = self.dir.join("go");
                for _ in 0..500 {
                    if go.exists() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
                assert!(go.exists(), "parent never completed the deletion");
            }
            self.inner.modify(provider_id, f).await
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        self.inner.delete(provider_id)
    }
}

/// The child half of the race: resolve the seeded stale credential
/// once through the file-backed store, drain pending mutations like
/// the runtime owner does at process exit, and print the outcome.
async fn race_child() {
    let dir = std::path::PathBuf::from(std::env::var(CHILD_DIR_ENV).expect("child dir"));
    let token_url = std::env::var(CHILD_URL_ENV).expect("token url");
    let mode = std::env::var(CHILD_MODE_ENV).unwrap_or_else(|_| "race".to_owned());
    let (file_store_credentials, _store) = file_credentials(&dir);
    let base: Arc<dyn CredentialStore> = Arc::new(file_store_credentials);
    let base: Arc<dyn CredentialStore> = if mode == "delete" {
        Arc::new(DeleteInterposer {
            inner: base,
            dir,
            fired: std::sync::atomic::AtomicBool::new(false),
        })
    } else {
        base
    };
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(SharedStore(base))));
    let store_for_models: Arc<dyn CredentialStore> = Arc::<RuntimeCredentials>::clone(&overlay);
    let models = race_models(store_for_models, &token_url);

    let resolved = models
        .get_auth(
            ProviderOrModel::Id(RACE_PROVIDER),
            &ovo_ai::auth::resolve::AuthResolutionOverrides::default(),
        )
        .await;
    overlay.settled().await.expect("settled");
    let outcome = match resolved {
        Ok(Some(result)) => result.auth.api_key.as_ref().map_or_else(
            || "no-key".to_owned(),
            |key| secrecy::ExposeSecret::expose_secret(key).to_owned(),
        ),
        Ok(None) => "none".to_owned(),
        Err(error) => format!("error:{error}"),
    };
    println!("outcome={outcome}");
}

fn spawn_race_child(
    exe: &std::path::Path,
    dir: &std::path::Path,
    token_url: &str,
    mode: &str,
) -> std::process::Child {
    std::process::Command::new(exe)
        .arg("credentials::oauth_process_race")
        .arg("--exact")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .env(CHILD_MODE_ENV, mode)
        .env(CHILD_DIR_ENV, dir)
        .env(CHILD_URL_ENV, token_url)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn race child")
}

/// Reap the child on test failure: a blocked store or a hung exchange
/// must not leave the process behind.
struct ChildGuard(std::process::Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        drop(self.0.kill());
        drop(self.0.wait());
    }
}

async fn wait_child(child: &mut std::process::Child) -> String {
    use std::io::Read as _;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        if let Ok(Some(_status)) = child.try_wait() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "race child never exited"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let mut output = String::new();
    if let Some(mut pipe) = child.stdout.take() {
        drop(pipe.read_to_string(&mut output));
    }
    if let Some(mut pipe) = child.stderr.take() {
        drop(pipe.read_to_string(&mut output));
    }
    output
}

fn read_auth_file(dir: &std::path::Path) -> serde_json::Value {
    ovo_ai::json::from_str(&std::fs::read_to_string(dir.join("auth.json")).expect("auth.json"))
        .expect("auth json")
}

fn wall_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_millis() as f64
}

/// Two independent file-store processes race one stale generation.
async fn race_two_processes(exe: &std::path::Path, server: &MockServer, token_url: &str) {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = ovo_config::AuthStore::new(&temp.path().join("auth.json"));
    store
        .set(RACE_PROVIDER, race_seed_credential())
        .expect("seed");
    let mut first = ChildGuard(spawn_race_child(exe, temp.path(), token_url, "race"));
    let mut second = ChildGuard(spawn_race_child(exe, temp.path(), token_url, "race"));
    let first_out = wait_child(&mut first.0).await;
    let second_out = wait_child(&mut second.0).await;
    let rotated = race_jwt("acct-race");
    for (name, out) in [("first", &first_out), ("second", &second_out)] {
        assert!(
            out.contains(&format!("outcome={rotated}")),
            "{name} resolves the rotated access token: {out}"
        );
    }
    let requests = server.received_requests().await.expect("requests");
    assert_eq!(
        requests.len(),
        1,
        "exactly one exchange across both processes"
    );
    let auth = read_auth_file(temp.path());
    let rotating = &auth[RACE_PROVIDER];
    assert_eq!(
        rotating["refresh"].as_str(),
        Some("rotated-refresh"),
        "the rotated refresh token is persisted: {rotating}"
    );
    assert_eq!(
        rotating["access"].as_str(),
        Some(race_jwt("acct-race").as_str()),
        "the rotated access token is persisted"
    );
    let expires = rotating["expires"].as_f64().expect("expires");
    assert!(
        expires > wall_ms() + 3_000_000.0,
        "the rotated token is fresh: {expires}"
    );
    // A restart rereads the disk state and resolves without a new
    // exchange.
    let mut restart = ChildGuard(spawn_race_child(exe, temp.path(), token_url, "race"));
    let restart_out = wait_child(&mut restart.0).await;
    assert!(
        restart_out.contains(&format!("outcome={rotated}")),
        "restart resolves the persisted rotation: {restart_out}"
    );
    assert_eq!(
        server.received_requests().await.expect("requests").len(),
        1,
        "the restart performs no exchange"
    );
}

/// Another process deletes the entry while the child holds its
/// mutation open before the lock: the resolution comes back empty and
/// nothing resurrects the credential.
async fn race_deletion(exe: &std::path::Path, token_url: &str) {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = ovo_config::AuthStore::new(&temp.path().join("auth.json"));
    store
        .set(RACE_PROVIDER, race_seed_credential())
        .expect("seed");
    let mut child = ChildGuard(spawn_race_child(exe, temp.path(), token_url, "delete"));
    let ready = temp.path().join("ready");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !ready.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "delete child never reached the mutation"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    store.remove(RACE_PROVIDER).expect("delete");
    std::fs::write(temp.path().join("go"), b"").expect("go sentinel");
    let out = wait_child(&mut child.0).await;
    assert!(
        out.contains("outcome=none"),
        "the deleted credential resolves as none: {out}"
    );
    let auth = read_auth_file(temp.path());
    assert!(
        auth.get(RACE_PROVIDER).is_none(),
        "no resurrection: the refresh must not write back the deleted entry: {auth}"
    );
}

/// The drain: a cancelled caller's detached rotation lands in the
/// file before `settled` returns.
async fn race_drain_after_cancellation(token_url: &str) {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = ovo_config::AuthStore::new(&temp.path().join("auth.json"));
    store
        .set(RACE_PROVIDER, race_seed_credential())
        .expect("seed");
    let (file_store_credentials, _store) = file_credentials(temp.path());
    let overlay = Arc::new(RuntimeCredentials::new(Box::new(file_store_credentials)));
    let store_for_models: Arc<dyn CredentialStore> = Arc::<RuntimeCredentials>::clone(&overlay);
    // The exchange announces itself and waits: the cancel lands while
    // the rotation is provably in flight.
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let gated: OauthRefresh = {
        let inner = endpoint_refresh(token_url);
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        Arc::new(move |credential, signal| {
            let inner = Arc::clone(&inner);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            Box::pin(async move {
                entered.notify_one();
                release.notified().await;
                (inner)(credential, signal).await
            })
        })
    };
    let models = race_models_with(store_for_models, gated);

    let cancel = tokio_util::sync::CancellationToken::new();
    let pending = {
        let models = Arc::clone(&models);
        let caller = cancel.clone();
        tokio::spawn(async move {
            models
                .get_auth(
                    ProviderOrModel::Id(RACE_PROVIDER),
                    &ovo_ai::auth::resolve::AuthResolutionOverrides {
                        signal: Some(caller),
                        ..ovo_ai::auth::resolve::AuthResolutionOverrides::default()
                    },
                )
                .await
        })
    };
    entered.notified().await;
    cancel.cancel();
    // The caller is gone; releasing the exchange lets the detached
    // rotation finish, and the drain must wait for it to persist
    // before the process would exit.
    release.notify_one();
    overlay.settled().await.expect("settled");
    let auth = read_auth_file(temp.path());
    assert_eq!(
        auth[RACE_PROVIDER]["refresh"].as_str(),
        Some("rotated-refresh"),
        "the detached rotation persists through the drain: {auth}"
    );
    let aborted = pending.await.expect("join");
    assert!(aborted.is_err(), "the cancelled caller errors");
}

/// parity: AI-AUTH-OAUTH — concurrent file-store processes rotate a
/// stale OAuth credential exactly once; deletion before the locked
/// recheck leaves no credential behind, a restart rereads the disk,
/// and the shutdown drain persists a cancelled caller's rotation.
#[tokio::test(flavor = "current_thread")]
async fn oauth_process_race() {
    if std::env::var_os(CHILD_ENV).is_some() {
        race_child().await;
        return;
    }

    failed_changes_preserve_the_file().await;

    let server = MockServer::start().await;
    let body = serde_json::json!({
        "access_token": race_jwt("acct-race"),
        "refresh_token": "rotated-refresh",
        "expires_in": 3600,
    });
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(
            ResponseTemplate::new(200)
                // The delay makes a missing drain observable: without
                // `settled` waiting out the exchange, the file check
                // would race the write.
                .set_delay(std::time::Duration::from_millis(150))
                .set_body_string(ovo_ai::json::to_string(&body).expect("body")),
        )
        .mount(&server)
        .await;
    let token_url = format!("{}/oauth/token", server.uri());
    let exe = std::env::current_exe().expect("test binary");

    race_two_processes(&exe, &server, &token_url).await;
    race_deletion(&exe, &token_url).await;
    race_drain_after_cancellation(&token_url).await;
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
