//! `FileCredentialStore` write-path tests — `host` feature.
#![cfg(feature = "host")]
//! parity: AI-AUTH-STORE — `auth-write.json` write vectors replayed
//! byte-for-byte; atomic temp-file writes; non-blocking executor use.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use ovo_ai::auth::config_value::CommandRunner;
use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::file::FileCredentialStore;
use ovo_ai::auth::store::CredentialStore;
use ovo_ai::auth::types::Credential;
use serde_json::Value;

use crate::support::js_value_eq;

struct FakeRunner;

impl CommandRunner for FakeRunner {
    fn run(&self, command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        let _ = command;
        Box::pin(async move { Some(String::from("fake-output")) })
    }
}

fn store(path: PathBuf) -> FileCredentialStore {
    FileCredentialStore::new(path, Box::new(MapEnv::new([])), Box::new(FakeRunner))
}

fn cases(path: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(format!(
        "{}/../../vectors/{path}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap_or_else(|e| panic!("read {path}: {e}"));
    let file: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    match file {
        Value::Array(cases) => cases,
        object => object["cases"]
            .as_array()
            .cloned()
            .unwrap_or_else(|| panic!("{path}: no cases")),
    }
}

fn temp_files(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir: {e}"))
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp"))
        .collect()
}

#[tokio::test]
async fn auth_write_vectors() {
    for case in cases("ai/auth-write.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let path = dir.path().join("auth.json");
        if let Some(seed) = case["seed"].as_str() {
            std::fs::write(&path, seed).unwrap_or_else(|e| panic!("{name}: seed: {e}"));
        }
        let store = store(path.clone());
        let results: Vec<Value> = Vec::new();
        let mut results = results;
        for op in case["ops"].as_array().cloned().unwrap_or_default() {
            let provider = op["provider"].as_str().unwrap_or_default().to_owned();
            match op["op"].as_str().unwrap_or_default() {
                "modify" => {
                    let credential: Credential = serde_json::from_value(op["credential"].clone())
                        .unwrap_or_else(|e| panic!("{name}: credential: {e}"));
                    let modify = move |_: Option<Credential>| -> Pin<
                        Box<dyn Future<Output = Option<Credential>> + Send>,
                    > {
                        Box::pin(async move { Some(credential) })
                    };
                    let written = store
                        .modify(&provider, Box::new(modify))
                        .await
                        .unwrap_or_else(|e| panic!("{name}: modify {provider}: {e}"));
                    results.push(
                        written
                            .map_or(Value::Null, |c| serde_json::to_value(c).unwrap_or_default()),
                    );
                }
                "delete" => {
                    store
                        .delete(&provider)
                        .await
                        .unwrap_or_else(|e| panic!("{name}: delete {provider}: {e}"));
                    results.push(Value::Null);
                }
                "read" => {
                    let read = store
                        .read(&provider)
                        .await
                        .unwrap_or_else(|e| panic!("{name}: read {provider}: {e}"));
                    results.push(
                        read.map_or(Value::Null, |c| serde_json::to_value(c).unwrap_or_default()),
                    );
                }
                other => panic!("{name}: unknown op {other}"),
            }
        }
        let expected = &case["expected"];
        for (index, (got, want)) in results
            .iter()
            .zip(expected["results"].as_array().cloned().unwrap_or_default())
            .enumerate()
        {
            assert!(
                js_value_eq(got, &want),
                "{name}: result {index}: {got} != {want}"
            );
        }
        let file = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: file: {e}"));
        assert_eq!(
            file,
            expected["file"].as_str().unwrap_or_default(),
            "{name}: file bytes differ"
        );
    }
}

#[tokio::test]
async fn leftover_temp_file_does_not_break_modify() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let path = dir.path().join("auth.json");
    let leftover = dir
        .path()
        .join(format!(".auth.json.tmp-{}", std::process::id()));
    std::fs::write(&leftover, b"junk").unwrap_or_else(|e| panic!("leftover: {e}"));
    let store = store(path.clone());
    let modify =
        |_: Option<Credential>| -> Pin<Box<dyn Future<Output = Option<Credential>> + Send>> {
            Box::pin(async {
                serde_json::from_value(serde_json::json!({"type": "api_key", "key": "sk"})).ok()
            })
        };
    store
        .modify("anthropic", Box::new(modify))
        .await
        .unwrap_or_else(|e| panic!("modify with leftover temp: {e}"));
    // The planted leftover is an unrelated file the store must not
    // touch; no NEW temp file may remain.
    let planted = leftover
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let remaining: Vec<_> = temp_files(dir.path())
        .into_iter()
        .filter(|name| *name != planted)
        .collect();
    assert!(
        remaining.is_empty(),
        "temp files remain after success: {remaining:?}"
    );
}

#[tokio::test]
async fn failed_write_leaves_no_temp_files() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    // A directory at the target path makes the final rename fail.
    let path = dir.path().join("auth.json");
    std::fs::create_dir(&path).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let store = store(path);
    let modify =
        |_: Option<Credential>| -> Pin<Box<dyn Future<Output = Option<Credential>> + Send>> {
            Box::pin(async {
                serde_json::from_value(serde_json::json!({"type": "api_key", "key": "sk"})).ok()
            })
        };
    let result = store.modify("anthropic", Box::new(modify)).await;
    assert!(result.is_err(), "modify onto a directory must fail");
    assert!(
        temp_files(dir.path()).is_empty(),
        "temp files remain after failure: {:?}",
        temp_files(dir.path())
    );
}

#[test]
fn modify_does_not_block_the_executor() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let path = dir.path().join("auth.json");
    let lock_path = dir.path().join("auth.json.lock");
    let (send, recv) = std::sync::mpsc::channel::<()>();
    let released = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let released_thread = std::sync::Arc::clone(&released);
    let holder = std::thread::spawn(move || {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .unwrap_or_else(|e| panic!("lock open: {e}"));
        file.lock().unwrap_or_else(|e| panic!("lock: {e}"));
        let how = match recv.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(()) => "signal",
            Err(_) => "timeout",
        };
        drop(file);
        *released_thread
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = how.to_owned();
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| panic!("runtime: {e}"));
    runtime.block_on(async {
        let store = store(path);
        let modifier = tokio::spawn(async move {
            let modify =
                |_: Option<Credential>| -> Pin<Box<dyn Future<Output = Option<Credential>> + Send>> {
                    Box::pin(async {
                        serde_json::from_value(serde_json::json!({"type": "api_key", "key": "sk"}))
                            .ok()
                    })
                };
            store.modify("anthropic", Box::new(modify)).await.ok();
        });
        let signaler = tokio::spawn(async move {
            tokio::task::yield_now().await;
            let _sent = send.send(());
        });
        drop(modifier.await);
        drop(signaler.await);
    });
    holder.join().unwrap_or_else(|_| panic!("holder panicked"));
    let how = released
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        how, "signal",
        "the lock holder must be released by the in-runtime signal, not the timeout"
    );
}
