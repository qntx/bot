//! `AuthStoreCredentials` — the async credential store over `ovo_config::AuthStore`.
//!
//! Upstream `AuthStorage.read`'s lazy key resolution (auth-storage.ts
//! L443-L449): a stored api-key value is a config value resolved at read
//! time through the credential's own `env` overlay — `$NAME`/`${NAME}`
//! templates and cached `!command` execution — and a value that does not
//! resolve reads as keyless.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use ovo_ai::auth::config_value::{CommandCache, CommandRunner, resolve_config_value};
use ovo_ai::auth::env::{Env, OverlayEnv};
use ovo_ai::auth::store::{CredentialStore, ModifyFn};
use ovo_ai::auth::types::{AuthError, Credential, CredentialInfo};
use ovo_ai::models_error::ModelsErrorCode;
use secrecy::{ExposeSecret as _, SecretString};

/// Async credential store over the blocking auth.json store.
///
/// Every store call runs in `tokio::task::spawn_blocking`; the store
/// itself stays synchronous. `read` resolves stored key templates and
/// commands like upstream's async `AuthStorage.read`; `list`,
/// `modify`, and `delete` never resolve keys.
pub struct AuthStoreCredentials {
    store: Arc<ovo_config::AuthStore>,
    env: Arc<dyn Env>,
    runner: Arc<dyn CommandRunner>,
    cache: Arc<CommandCache>,
}

impl std::fmt::Debug for AuthStoreCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthStoreCredentials")
            .finish_non_exhaustive()
    }
}

impl AuthStoreCredentials {
    /// Wrap `store` with the resolution environment, command runner, and
    /// process-lifetime command cache.
    #[must_use]
    pub fn new(
        store: Arc<ovo_config::AuthStore>,
        env: Arc<dyn Env>,
        runner: Arc<dyn CommandRunner>,
        cache: Arc<CommandCache>,
    ) -> Self {
        Self {
            store,
            env,
            runner,
            cache,
        }
    }

    fn auth_error(provider_id: &str, error: &ovo_config::auth::AuthStoreError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("Credential store operation failed for {provider_id}: {error}"),
        )
    }

    fn join_error(error: &tokio::task::JoinError) -> AuthError {
        AuthError::models(
            ModelsErrorCode::Auth,
            format!("blocking credential store task failed: {error}"),
        )
    }

    async fn read_blocking(&self, provider_id: &str) -> Result<Option<Credential>, AuthError> {
        let store = Arc::clone(&self.store);
        let provider = provider_id.to_owned();
        tokio::task::spawn_blocking(move || store.read(&provider))
            .await
            .map_err(|error| Self::join_error(&error))?
            .map_err(|error| Self::auth_error(provider_id, &error))
    }

    /// `AuthStorage.read`'s resolution: templates through the credential
    /// `env` overlay over the ambient environment, commands through the
    /// cache. An unresolvable value reads as keyless, so resolution falls
    /// through to the environment exactly like upstream.
    async fn resolve_stored(&self, credential: Credential) -> Credential {
        let Credential::ApiKey(api_key) = &credential else {
            return credential;
        };
        let Some(key) = api_key.key.as_ref() else {
            return credential;
        };
        let raw = key.expose_secret().to_owned();
        let overlay = api_key.env.clone().unwrap_or_default();
        let scoped = OverlayEnv::new(&overlay, self.env.as_ref());
        let resolved =
            resolve_config_value(&raw, &scoped, self.runner.as_ref(), self.cache.as_ref()).await;
        let mut out = credential.clone();
        if let Credential::ApiKey(out_key) = &mut out {
            out_key.key = resolved.map(SecretString::from);
        }
        out
    }
}

type ModifyTask =
    tokio::task::JoinHandle<Result<Option<Credential>, ovo_config::auth::AuthStoreError>>;

/// Spawn the blocking half of a `modify` transaction. The file lock is
/// taken before the credential is read and stays held through the
/// write, so the callback's decision is the only write serialization
/// point shared with every process using this file. The worker sends
/// the lock-held credential over the oneshot and waits on the channel
/// for the write decision; a disconnected channel means nothing is
/// written.
fn begin_modify_transaction(
    store: &Arc<ovo_config::AuthStore>,
    provider_id: &str,
) -> (
    ModifyTask,
    tokio::sync::oneshot::Receiver<Option<Credential>>,
    std::sync::mpsc::Sender<Option<Credential>>,
) {
    let store = Arc::clone(store);
    let provider = provider_id.to_owned();
    let (current_tx, current_rx) = tokio::sync::oneshot::channel::<Option<Credential>>();
    let (decision_tx, decision_rx) = std::sync::mpsc::channel::<Option<Credential>>();
    let task = tokio::task::spawn_blocking(move || {
        store.modify(&provider, move |current| {
            if current_tx.send(current).is_err() {
                return Ok(None);
            }
            Ok(decision_rx.recv().unwrap_or_default())
        })
    });
    (task, current_rx, decision_tx)
}

impl CredentialStore for AuthStoreCredentials {
    fn read<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let credential = self.read_blocking(provider_id).await?;
            Ok(match credential {
                Some(credential) => Some(self.resolve_stored(credential).await),
                None => None,
            })
        })
    }

    fn list(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CredentialInfo>, AuthError>> + Send + '_>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            tokio::task::spawn_blocking(move || store.list())
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::auth_error("", &error))
        })
    }

    fn modify<'a>(
        &'a self,
        provider_id: &'a str,
        f: ModifyFn<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Credential>, AuthError>> + Send + 'a>> {
        Box::pin(async move {
            // One blocking transaction. The callback itself runs on
            // the async side — no async mutex is held across the
            // network exchange and no blocking call happens on an
            // async thread. Dropping this future drops the decision
            // sender, so the worker writes nothing and releases the
            // lock instead of waiting forever.
            let (task, current_rx, decision_tx) =
                begin_modify_transaction(&self.store, provider_id);
            let Ok(current) = current_rx.await else {
                // The transaction ended before the callback stage: a
                // store failure, never a credential decision.
                return task
                    .await
                    .map_err(|error| Self::join_error(&error))?
                    .map_err(|error| Self::auth_error(provider_id, &error));
            };
            let result = f(current).await;
            let decision = match &result {
                Ok(Some(next)) => Some(next.clone()),
                _ => None,
            };
            // The write decision is lossy by design: when the worker
            // already failed, the join below surfaces the store error.
            drop(decision_tx.send(decision));
            let outcome = task
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::auth_error(provider_id, &error));
            // A rejected callback is the modify rejection exactly like
            // upstream: its error propagates and nothing was written.
            // The store error can only matter when the callback
            // accepted the write.
            match result {
                Err(error) => Err(error),
                Ok(_) => outcome,
            }
        })
    }

    fn delete<'a>(
        &'a self,
        provider_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthError>> + Send + 'a>> {
        Box::pin(async move {
            let store = Arc::clone(&self.store);
            let provider = provider_id.to_owned();
            tokio::task::spawn_blocking(move || store.remove(&provider))
                .await
                .map_err(|error| Self::join_error(&error))?
                .map_err(|error| Self::auth_error(provider_id, &error))
        })
    }
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ai::auth::env::MapEnv;
    use ovo_ai::auth::types::ApiKeyCredential;

    use super::*;

    #[derive(Debug)]
    struct CountingRunner {
        calls: Arc<AtomicUsize>,
    }

    impl CommandRunner for CountingRunner {
        fn run(&self, _command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Some(String::from("command-key")) })
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        auth_path: std::path::PathBuf,
        store: Arc<ovo_config::AuthStore>,
        credentials: AuthStoreCredentials,
        calls: Arc<AtomicUsize>,
    }

    fn fixture(ambient: &[(&str, &str)]) -> Fixture {
        let dir = tempfile::tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        let store = Arc::new(ovo_config::AuthStore::new(&auth_path));
        let env: Arc<dyn Env> = Arc::new(MapEnv::new(
            ambient
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
        ));
        let calls = Arc::new(AtomicUsize::new(0));
        let runner: Arc<dyn CommandRunner> = Arc::new(CountingRunner {
            calls: Arc::clone(&calls),
        });
        let credentials = AuthStoreCredentials::new(
            Arc::clone(&store),
            env,
            runner,
            Arc::new(CommandCache::default()),
        );
        Fixture {
            _dir: dir,
            auth_path,
            store,
            credentials,
            calls,
        }
    }

    fn api_key(key: &str, env: Option<serde_json::Map<String, serde_json::Value>>) -> Credential {
        Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from(key)),
            env,
        })
    }

    fn read_key(credential: &Credential) -> Option<String> {
        let Credential::ApiKey(api_key) = credential else {
            panic!("expected api key");
        };
        api_key
            .key
            .as_ref()
            .map(|key| key.expose_secret().to_owned())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stored_env_template_resolves_through_the_credential_overlay_first() {
        let fixture = fixture(&[("MY_KEY", "ambient-value")]);
        let mut overlay = serde_json::Map::new();
        overlay.insert(
            String::from("MY_KEY"),
            serde_json::Value::from("overlay-value"),
        );
        fixture
            .store
            .set("overlaid", api_key("$MY_KEY", Some(overlay)))
            .expect("set");
        let read = fixture
            .credentials
            .read("overlaid")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&read).as_deref(), Some("overlay-value"));

        // Without the overlay entry the ambient environment resolves.
        fixture
            .store
            .set("ambient", api_key("$MY_KEY", None))
            .expect("set");
        let ambient_read = fixture
            .credentials
            .read("ambient")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&ambient_read).as_deref(), Some("ambient-value"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stored_command_resolves_once_through_the_cache() {
        let fixture = fixture(&[]);
        fixture
            .store
            .set("prov", api_key("!give-key", None))
            .expect("set");
        for _ in 0..2 {
            let read = fixture
                .credentials
                .read("prov")
                .await
                .expect("read")
                .expect("credential");
            assert_eq!(read_key(&read).as_deref(), Some("command-key"));
        }
        assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unresolvable_template_reads_as_keyless() {
        let fixture = fixture(&[]);
        fixture
            .store
            .set("prov", api_key("$MISSING", None))
            .expect("set");
        let read = fixture
            .credentials
            .read("prov")
            .await
            .expect("read")
            .expect("credential");
        assert_eq!(read_key(&read), None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn modify_writes_through_to_auth_json_and_list_reflects_it() {
        let fixture = fixture(&[]);
        let written = api_key("literal-key", None);
        let result = fixture
            .credentials
            .modify(
                "newprov",
                Box::new(move |_current| Box::pin(async move { Ok(Some(written)) })),
            )
            .await
            .expect("modify");
        assert!(result.is_some());
        let on_disk = std::fs::read_to_string(&fixture.auth_path).expect("auth.json");
        assert!(on_disk.contains("newprov"));
        let listed = fixture.credentials.list().await.expect("list");
        assert!(
            listed
                .iter()
                .any(|info| info.provider_id == "newprov" && info.type_ == "api_key")
        );
    }
}
