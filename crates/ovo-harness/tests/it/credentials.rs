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

const NOW: f64 = 1_800_000_000_000.0;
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

fn frozen_clock() -> ovo_ai::auth::AuthClock {
    Arc::new(|| NOW)
}

fn race_seed_credential(remaining: f64) -> Credential {
    use ovo_ai::auth::types::OAuthCredential;
    Credential::OAuth(OAuthCredential {
        access: SecretString::from("stale-access".to_owned()),
        refresh: SecretString::from("stale-refresh".to_owned()),
        expires: NOW + remaining,
        extra: serde_json::Map::from_iter([("extension".into(), serde_json::json!([u64::MAX]))]),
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
                &frozen_clock(),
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
    options.clock = Some(frozen_clock());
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
                is_subscription: false,
                login_label: None,
                signed_in_label: None,
                login: None,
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

#[test]
fn oauth_model_listing_leaves_a_worker_for_the_lock_holder() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (credentials, store) = file_credentials(temp.path());
    store
        .set(RACE_PROVIDER, race_seed_credential(0.0))
        .expect("seed expired OAuth");
    let credentials = Arc::new(RuntimeCredentials::new(Box::new(credentials)));
    let models = race_models_with(
        credentials.clone(),
        Arc::new(|_, _| panic!("listing must not refresh")),
    );
    let faux = ovo_testkit::faux::faux_provider(FauxOptions::default()).expect("ambient");
    models.set_provider(faux.provider);
    let lock = temp.path().join("auth.json.lock");
    std::fs::create_dir(&lock).expect("hold auth lock");

    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
            let listing = async { tokio::join!(models.get_available(None), credentials.list()) };
            tokio::pin!(listing);
            assert!(futures::poll!(&mut listing).is_pending());
            // An exchange holding the file lock can itself need blocking work (e.g. DNS).
            let progress = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                tokio::task::spawn_blocking(|| ()),
            )
            .await;
            std::fs::remove_dir(lock).expect("release auth lock");
            progress
                .expect("readers exhausted the worker pool")
                .expect("worker");
            let (available, stored) = listing.await;
            assert_eq!(stored.expect("metadata").len(), 1);
            let providers: Vec<_> = available
                .expect("available")
                .into_iter()
                .map(|model| model.provider.to_string())
                .collect();
            assert_eq!(providers, [RACE_PROVIDER, "faux"]);
        });
}

/// Pause after the optimistic read so both processes see the same
/// generation, or so the parent can delete before the locked recheck.
struct BeforeRecheck {
    inner: AuthStoreCredentials,
    dir: std::path::PathBuf,
    ready: String,
}

impl CredentialStore for BeforeRecheck {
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
        mutation: ovo_ai::auth::CredentialMutation,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            std::fs::write(self.dir.join(&self.ready), b"").expect("ready sentinel");
            wait_for_file(&self.dir.join("go")).await;
            self.inner.mutate(provider_id, mutation).await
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
    let base: Box<dyn CredentialStore> = if mode == "race" {
        Box::new(file_store_credentials)
    } else {
        Box::new(BeforeRecheck {
            inner: file_store_credentials,
            dir,
            ready: mode,
        })
    };
    let overlay = Arc::new(RuntimeCredentials::new(base));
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
        Ok(Some(result)) => match result
            .auth
            .api_key
            .as_ref()
            .map(secrecy::ExposeSecret::expose_secret)
        {
            Some("stale-access") => "original".to_owned(),
            Some(value) if value == race_jwt("acct-race") => "rotated".to_owned(),
            _ => panic!("unexpected token generation"),
        },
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
        if let Some(status) = child.try_wait().expect("wait for child") {
            assert!(status.success(), "child exited with {status}");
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

async fn wait_for_file(path: &std::path::Path) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !path.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "missing race sentinel: {}",
            path.display()
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

async fn resolve_file(
    dir: &std::path::Path,
    url: &str,
) -> Result<(), ovo_ai::models_error::ModelsError> {
    let (credentials, _) = file_credentials(dir);
    race_models(Arc::new(credentials), url)
        .get_auth(
            ProviderOrModel::Id(RACE_PROVIDER),
            &ovo_ai::auth::AuthResolutionOverrides::default(),
        )
        .await
        .map(|_| ())
}

async fn rotation_endpoint(access: String) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "access_token": access, "refresh_token": "rotated-refresh", "expires_in": 3600,
        })))
        .mount(&server)
        .await;
    server
}

async fn refused_document(prepare: impl FnOnce(&std::path::Path)) {
    let temp = tempfile::tempdir().expect("tempdir");
    let file = temp.path().join("auth.json");
    let store = ovo_config::AuthStore::new(&file);
    store
        .set(RACE_PROVIDER, race_seed_credential(300_000.0))
        .expect("seed");
    prepare(&file);
    let before = std::fs::read(&file).expect("seed bytes");
    let permissions = std::fs::metadata(&file).expect("seed mode").permissions();
    let server = rotation_endpoint(race_jwt("acct-race")).await;
    let result = resolve_file(temp.path(), &format!("{}/oauth/token", server.uri())).await;
    assert_eq!(
        server.received_requests().await.expect("requests").len(),
        0,
        "refusal precedes dispatch"
    );
    assert_eq!(
        result.expect_err("refusal").code,
        ModelsErrorCode::Auth,
        "store failure"
    );
    assert!(
        std::fs::read(&file).expect("read") == before,
        "original bytes"
    );
    assert_eq!(
        std::fs::metadata(&file).expect("metadata").permissions(),
        permissions,
        "original permissions"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn oauth_readonly_file_never_spends_the_grant() {
    use std::os::unix::fs::PermissionsExt as _;
    refused_document(|file| {
        std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o400)).unwrap();
    })
    .await;
}

#[tokio::test]
async fn oauth_unpaired_surrogate_never_collapses_sibling_keys() {
    refused_document(|file| {
        let original = std::fs::read_to_string(file).unwrap();
        let siblings = r#"{"\ud800":{"type":"api_key","key":"first"},"\ufffd":{"type":"api_key","key":"second"},"#;
        std::fs::write(file, original.replacen('{', siblings, 1)).unwrap();
    }).await;
}

#[tokio::test]
async fn oauth_bad_claim_padding_never_replaces_the_entry() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("auth.json");
    let store = ovo_config::AuthStore::new(&file);
    store.set(RACE_PROVIDER, race_seed_credential(0.0)).unwrap();
    let before = std::fs::read(&file).unwrap();
    let mut token = race_jwt("acct-x");
    token.insert_str(token.rfind('.').unwrap(), "===");
    let server = rotation_endpoint(token).await;
    let error = resolve_file(temp.path(), &format!("{}/oauth/token", server.uri()))
        .await
        .unwrap_err();
    assert_eq!(error.code, ModelsErrorCode::Oauth);
    assert_eq!(error.to_string(), "OAuth refresh failed for rotating");
    assert_eq!(std::fs::read(&file).unwrap(), before);
}

async fn queued_pair(exe: &std::path::Path, dir: &std::path::Path, url: &str) -> [ChildGuard; 2] {
    let children = ["first", "second"].map(|id| ChildGuard(spawn_race_child(exe, dir, url, id)));
    for ready in ["first", "second"] {
        wait_for_file(&dir.join(ready)).await;
    }
    std::fs::write(dir.join("go"), b"").expect("release both children");
    children
}

async fn consume_grant(stream: &mut tokio::net::TcpStream) {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, BufReader};
    let mut reader = BufReader::new(stream);
    let mut len = None;
    loop {
        let mut line = String::new();
        assert_ne!(
            reader.read_line(&mut line).await.expect("header"),
            0,
            "incomplete POST"
        );
        if line == "\r\n" {
            break;
        }
        if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            len = Some(n.trim().parse::<usize>().expect("length"));
        }
    }
    let mut body = vec![0; len.expect("content length")];
    reader.read_exact(&mut body).await.expect("complete body");
    assert!(
        String::from_utf8(body)
            .expect("form")
            .contains("refresh_token=stale-refresh"),
        "only the seeded generation can be exchanged"
    );
}

#[tokio::test]
async fn oauth_lost_reply_blocks_queued_and_restarted_processes() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/oauth/token", listener.local_addr().unwrap());
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("auth.json");
    let store = ovo_config::AuthStore::new(&file);
    store
        .set(RACE_PROVIDER, race_seed_credential(300_000.0))
        .unwrap();
    let before = std::fs::read(&file).unwrap();
    let exe = std::env::current_exe().unwrap();
    let [mut first, mut second] = queued_pair(&exe, temp.path(), &url).await;
    let marker = || {
        std::fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|entry| {
                entry
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("auth.json.pending-")
            })
    };
    let mut posts = 0;
    let consume = async {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            consume_grant(&mut stream).await;
            let pending = marker().expect("reservation precedes the POST");
            let record = std::fs::read_to_string(&pending).unwrap();
            assert!(!record.contains("stale-refresh"));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                assert_eq!(
                    std::fs::metadata(pending).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
            posts += 1;
        }
    };
    let run = async {
        let first = wait_child(&mut first.0).await;
        let second = wait_child(&mut second.0).await;
        let mut child = ChildGuard(spawn_race_child(&exe, temp.path(), &url, "race"));
        let restart = wait_child(&mut child.0).await;
        [first, second, restart]
    };
    let results = tokio::select! { results = run => results, () = consume => unreachable!() };
    assert_eq!(posts, 1);
    assert_eq!(
        results
            .iter()
            .filter(|out| out.contains("outcome=error:OAuth refresh failed for rotating"))
            .count(),
        1
    );
    assert_eq!(
        results
            .iter()
            .filter(|out| out
                .contains("outcome=error:OAuth refresh outcome unknown for rotating; log in again"))
            .count(),
        2
    );
    assert_eq!(std::fs::read(&file).unwrap(), before);
    let pending = marker().unwrap();
    let record = std::fs::read(&pending).unwrap();
    let server = rotation_endpoint(race_jwt("acct-race")).await;
    let next_url = format!("{}/oauth/token", server.uri());
    for corrupt in [vec![], vec![b'0'; 65], vec![b'x'; 64]] {
        std::fs::write(&pending, &corrupt).unwrap();
        let error = resolve_file(temp.path(), &next_url).await.unwrap_err();
        assert_eq!(error.code, ModelsErrorCode::Auth);
        assert_eq!(std::fs::read(&pending).unwrap(), corrupt);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    std::fs::write(pending, record).unwrap();
    let Credential::OAuth(mut replacement) = race_seed_credential(0.0) else {
        unreachable!()
    };
    replacement.refresh = SecretString::from("new-generation".to_owned());
    store
        .set(RACE_PROVIDER, Credential::OAuth(replacement))
        .unwrap();
    resolve_file(temp.path(), &next_url).await.unwrap();
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    assert!(marker().is_none(), "commit resolves the reservation");
}

/// Two independent file-store processes race one stale generation.
async fn race_two_processes(exe: &std::path::Path, server: &MockServer, token_url: &str) {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = ovo_config::AuthStore::new(&temp.path().join("auth.json"));
    store
        .set(RACE_PROVIDER, race_seed_credential(300_001.0))
        .expect("seed fresh");
    let mut fresh = ["race", "race"]
        .map(|mode| ChildGuard(spawn_race_child(exe, temp.path(), token_url, mode)));
    for child in &mut fresh {
        assert!(
            wait_child(&mut child.0).await.contains("outcome=original"),
            "fresh token must be reused"
        );
    }
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty(),
        "no exchange at 300001 ms"
    );
    store
        .set(RACE_PROVIDER, race_seed_credential(300_000.0))
        .expect("seed stale");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            temp.path().join("auth.json"),
            std::fs::Permissions::from_mode(0o644),
        )
        .expect("seed shared permissions");
    }
    let [mut first, mut second] = queued_pair(exe, temp.path(), token_url).await;
    let first_out = wait_child(&mut first.0).await;
    let second_out = wait_child(&mut second.0).await;
    let rotated = "rotated";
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
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let permissions = std::fs::metadata(temp.path().join("auth.json"))
            .expect("rotated file")
            .permissions();
        assert_eq!(
            permissions.mode() & 0o777,
            0o600,
            "rotation must replace with a private file"
        );
    }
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
    assert_eq!(expires, NOW + 3_600_000.0, "expiry uses the injected clock");
    assert_eq!(
        rotating["extension"],
        serde_json::json!([u64::MAX]),
        "unknown fields survive rotation"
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
        .set(RACE_PROVIDER, race_seed_credential(300_000.0))
        .expect("seed");
    let mut child = ChildGuard(spawn_race_child(exe, temp.path(), token_url, "delete"));
    wait_for_file(&temp.path().join("delete")).await;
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
        .set(RACE_PROVIDER, race_seed_credential(300_000.0))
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
    let drain = overlay.settled();
    tokio::pin!(drain);
    assert!(
        futures::poll!(&mut drain).is_pending(),
        "drain returned before persistence"
    );
    release.notify_one();
    drain.await.expect("settled");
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

    let server = rotation_endpoint(race_jwt("acct-race")).await;
    let token_url = format!("{}/oauth/token", server.uri());
    let exe = std::env::current_exe().expect("test binary");

    race_two_processes(&exe, &server, &token_url).await;
    race_deletion(&exe, &token_url).await;
    race_drain_after_cancellation(&token_url).await;
}

async fn dropped_waiter(delete: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let (credentials, store) = file_credentials(temp.path());
    store
        .set("old", api_key_credential("before"))
        .expect("seed");
    let runtime = RuntimeCredentials::new(Box::new(credentials));
    let (entered, ready) = tokio::sync::oneshot::channel();
    let (release, gate) = tokio::sync::oneshot::channel();
    let (other, _) = file_credentials(temp.path());
    let writer: &dyn CredentialStore = if delete { &other } else { &runtime };
    let mut change = writer.modify(
        "new",
        Box::new(move |_| {
            Box::pin(async move {
                entered.send(()).expect("callback entry");
                gate.await.expect("release");
                Ok(Some(api_key_credential("after")))
            })
        }),
    );
    tokio::select! { signal = ready => signal.expect("entered"), result = &mut change => panic!("early result: {result:?}") }
    if delete {
        let mut deletion = runtime.delete("old");
        assert!(
            futures::poll!(&mut deletion).is_pending(),
            "blocked on the first writer"
        );
        drop(deletion);
    }
    drop(change);
    let drain = runtime.settled();
    tokio::pin!(drain);
    let waiting = futures::poll!(&mut drain).is_pending();
    release.send(()).expect("release writer");
    assert!(waiting, "a detached mutation is still pending");
    drain.await.expect("settled");
    assert!(store.has("new").expect("read new"), "writer committed");
    assert_eq!(
        store.has("old").expect("read old"),
        !delete,
        "delete committed when requested"
    );
}

#[tokio::test]
async fn oauth_drain_tracks_dropped_modify() {
    dropped_waiter(false).await;
}

#[tokio::test]
async fn oauth_drain_tracks_dropped_delete() {
    dropped_waiter(true).await;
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
