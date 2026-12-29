//! Legacy ovo-ai auth.json vectors replayed against `AuthStore`.
//!
//! parity: AI-AUTH-STORE — auth.json read/validate round-trips and
//! byte-exact write vectors, now owned by ovo-config's blocking store.

use std::future::Future;
use std::pin::Pin;

use ovo_ai::auth::{
    ApiKeyCredential, CommandCache, CommandRunner, Credential, MapEnv, OverlayEnv,
    is_command_config_value, resolve_config_value,
};
use ovo_config::AuthStore;
use ovo_testkit::support::{js_value_eq, vector_cases};
use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;

struct FakeRunner;

impl CommandRunner for FakeRunner {
    fn run(&self, command: &str) -> Pin<Box<dyn Future<Output = Option<String>> + Send + '_>> {
        let _ = command;
        Box::pin(async move { Some(String::from("fake-output")) })
    }
}

/// Apply the legacy file store's read-time resolution: templates resolve
/// against credential env over the process snapshot; commands remain raw.
fn resolve_read(credential: Credential) -> Credential {
    let Credential::ApiKey(api) = credential.clone() else {
        return credential;
    };
    let Some(key) = api.key.clone() else {
        return credential;
    };
    let raw = key.expose_secret();
    if is_command_config_value(raw) {
        return credential;
    }
    let base = MapEnv::new([]);
    let overlay_env;
    let env: &dyn ovo_ai::auth::Env = if let Some(overlay) = &api.env {
        overlay_env = OverlayEnv::new(overlay, &base);
        &overlay_env
    } else {
        &base
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap_or_else(|e| panic!("runtime: {e}"));
    let cache = CommandCache::default();
    let resolved = runtime.block_on(resolve_config_value(raw, env, &FakeRunner, &cache));
    Credential::ApiKey(ApiKeyCredential {
        key: resolved.map(SecretString::from),
        env: api.env.clone(),
    })
}

fn credential_json(credential: Option<Credential>) -> Value {
    credential.map_or(Value::Null, |c| {
        serde_json::to_value(c).unwrap_or_else(|e| panic!("credential json: {e}"))
    })
}

#[test]
fn auth_store_vectors() {
    for case in vector_cases("vectors/ai/auth-store.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let path = dir.path().join("auth.json");
        std::fs::write(
            &path,
            ovo_ai::json::to_string_pretty(&case["data"]).unwrap_or_default(),
        )
        .unwrap_or_else(|e| panic!("{name}: write: {e}"));
        let store = AuthStore::new(&path);
        let expected = &case["expected"];
        if let Some(error) = expected["error"].as_str() {
            let err = store
                .list()
                .err()
                .unwrap_or_else(|| panic!("{name}: expected error"));
            assert_eq!(err.to_string(), error, "{name}: error");
            continue;
        }
        for (provider, expected_credential) in
            expected["read"].as_object().cloned().unwrap_or_default()
        {
            let got = store
                .read(&provider)
                .unwrap_or_else(|e| panic!("{name}: read {provider}: {e}"))
                .map(resolve_read);
            assert!(
                js_value_eq(&credential_json(got), &expected_credential),
                "{name}: read {provider}"
            );
        }
        let list = store.list().unwrap_or_else(|e| panic!("{name}: list: {e}"));
        let list_json = Value::Array(
            list.into_iter()
                .map(|info| serde_json::json!({"providerId": info.provider_id, "type": info.type_}))
                .collect(),
        );
        assert!(
            js_value_eq(&list_json, &expected["list"]),
            "{name}: list: {list_json} != {}",
            expected["list"]
        );
    }
}

#[test]
fn auth_write_vectors() {
    for case in vector_cases("vectors/ai/auth-write.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let path = dir.path().join("auth.json");
        if let Some(seed) = case["seed"].as_str() {
            std::fs::write(&path, seed).unwrap_or_else(|e| panic!("{name}: seed: {e}"));
        }
        let store = AuthStore::new(&path);
        let mut results = Vec::new();
        for op in case["ops"].as_array().cloned().unwrap_or_default() {
            let provider = op["provider"].as_str().unwrap_or_default();
            match op["op"].as_str().unwrap_or_default() {
                "modify" => {
                    let credential: Credential = serde_json::from_value(op["credential"].clone())
                        .unwrap_or_else(|e| panic!("{name}: credential: {e}"));
                    let written = store
                        .modify(provider, |_| Ok(Some(credential)))
                        .unwrap_or_else(|e| panic!("{name}: modify {provider}: {e}"));
                    results.push(credential_json(written));
                }
                "delete" => {
                    store
                        .remove(provider)
                        .unwrap_or_else(|e| panic!("{name}: delete {provider}: {e}"));
                    results.push(Value::Null);
                }
                "read" => {
                    let read = store
                        .read(provider)
                        .unwrap_or_else(|e| panic!("{name}: read {provider}: {e}"))
                        .map(resolve_read);
                    results.push(credential_json(read));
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
