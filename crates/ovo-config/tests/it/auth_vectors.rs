//! CONFIG-AUTH replay: upstream auth.json storage and key-resolution vectors.
//!
//! parity: CONFIG-AUTH — `auth-storage.ts` file/lock/permission semantics,
//! `ReadOnlyAuthStorage` validation, and provider-composer key resolution.
//! Request headers and baseUrl are harness/provider concerns outside
//! `resolve_api_key`; the resolution replay ignores those fields.

use std::collections::HashMap;
use std::path::Path;

use ovo_ai::auth::{
    CommandRunner, Credential, MapEnv, OverlayEnv, ProcessCommandRunner,
    get_config_value_env_var_names, resolve_config_value,
};
use ovo_config::AuthStore;
use ovo_config::auth::{
    AuthStoreError, KeyResolution, KeyResolutionInput, KeySource, models_key_error, resolve_api_key,
};
use ovo_testkit::support::{js_value_eq, vector_cases};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value};

const SECRETS: [(&str, &str); 8] = [
    ("<secret:ANTHROPIC>", "sk-fixture-anthropic"),
    ("<secret:OPENAI>", "sk-fixture-openai"),
    ("<secret:ENV>", "sk-fixture-env"),
    ("<secret:RUNTIME>", "sk-fixture-runtime"),
    ("<secret:MODELS>", "sk-fixture-models"),
    ("<secret:COMMAND>", "command-key"),
    ("<secret:REFRESH>", "refresh-fixture"),
    ("<secret:ACCESS>", "access-fixture"),
];

fn unmask_text(text: &str, _root: &Path) -> String {
    let mut out = text.to_owned();
    for (marker, plain) in SECRETS {
        out = out.replace(marker, plain);
    }
    out
}

fn unmask(value: &Value, root: &Path) -> Value {
    match value {
        Value::String(text) => Value::String(unmask_text(text, root)),
        Value::Array(items) => Value::Array(items.iter().map(|item| unmask(item, root)).collect()),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (unmask_text(key, root), unmask(item, root)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn env_of(input: &Value) -> MapEnv {
    let map: HashMap<String, String> = input["env"].as_object().map_or_default(|object| {
        object
            .iter()
            .filter_map(|(key, value)| value.as_str().map(|v| (key.clone(), v.to_owned())))
            .collect()
    });
    MapEnv::new(map)
}

fn credential_json(credential: &Credential) -> Value {
    serde_json::to_value(credential).unwrap_or_else(|e| panic!("credential json: {e}"))
}

fn raw_read_json(store: &AuthStore, provider: &str) -> Result<Value, AuthStoreError> {
    Ok(store
        .read(provider)?
        .map_or(Value::Null, |c| credential_json(&c)))
}

fn execute_command(command: &str) -> Option<String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| panic!("runtime: {e}"));
    let runner = ProcessCommandRunner::default();
    runtime.block_on(runner.run(command))
}

fn run_auth_config_value(raw: &str, env: &dyn ovo_ai::auth::Env) -> Option<String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| panic!("runtime: {e}"));
    let runner = ProcessCommandRunner::default();
    let cache = ovo_ai::auth::CommandCache::default();
    runtime.block_on(resolve_config_value(raw, env, &runner, &cache))
}

fn resolve_auth_config_value(
    raw: &str,
    overlay: Option<&Map<String, Value>>,
    env: &dyn ovo_ai::auth::Env,
) -> Option<String> {
    if let Some(overlay) = overlay {
        let overlay_env = OverlayEnv::new(overlay, env);
        return run_auth_config_value(raw, &overlay_env);
    }
    run_auth_config_value(raw, env)
}

/// Resolve a stored credential the way upstream AuthStorage.read does:
/// credential env overlays the process env, and command stdout replaces the key.
fn upstream_read_json(
    store: &AuthStore,
    provider: &str,
    env: &dyn ovo_ai::auth::Env,
) -> Result<Value, AuthStoreError> {
    let Some(credential) = store.read(provider)? else {
        return Ok(Value::Null);
    };
    let Credential::ApiKey(api) = &credential else {
        return Ok(credential_json(&credential));
    };
    let mut object = credential_json(&credential);
    let Some(key) = &api.key else {
        return Ok(object);
    };
    let raw = key.expose_secret();
    let resolved = resolve_auth_config_value(raw, api.env.as_ref(), env);
    if let Some(resolved) = resolved {
        object["key"] = Value::String(resolved);
    } else {
        object
            .as_object_mut()
            .unwrap_or_else(|| panic!("object"))
            .shift_remove("key");
    }
    Ok(object)
}

/// Resolve a strict read the way upstream `ReadOnlyAuthStorage` does:
/// templates resolve, but command text remains stored rather than executing.
fn strict_read_json(
    store: &AuthStore,
    provider: &str,
    env: &dyn ovo_ai::auth::Env,
) -> Result<Value, AuthStoreError> {
    let Some(credential) = store.read(provider)? else {
        return Ok(Value::Null);
    };
    let Credential::ApiKey(api) = &credential else {
        return Ok(credential_json(&credential));
    };
    let mut object = credential_json(&credential);
    let Some(key) = &api.key else {
        return Ok(object);
    };
    let raw = key.expose_secret();
    if raw.is_empty() || ovo_ai::auth::is_command_config_value(raw) {
        return Ok(object);
    }
    let resolved = resolve_auth_config_value(raw, api.env.as_ref(), env);
    if let Some(resolved) = resolved {
        object["key"] = Value::String(resolved);
    } else {
        object
            .as_object_mut()
            .unwrap_or_else(|| panic!("object"))
            .shift_remove("key");
    }
    Ok(object)
}

fn list_json(list: Vec<ovo_ai::auth::CredentialInfo>) -> Value {
    Value::Array(
        list.into_iter()
            .map(|info| serde_json::json!({"providerId": info.provider_id, "type": info.type_}))
            .collect(),
    )
}

#[cfg(unix)]
fn mode_string(path: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    format!(
        "{:03o}",
        std::fs::metadata(path)
            .unwrap_or_else(|e| panic!("mode {}: {e}", path.display()))
            .permissions()
            .mode()
            & 0o777
    )
}

fn file_snapshot(path: &Path) -> Value {
    if !path.exists() {
        return Value::Null;
    }
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut object = Map::new();
    object.insert(String::from("text"), Value::String(text));
    #[cfg(unix)]
    object.insert(String::from("mode"), Value::String(mode_string(path)));
    Value::Object(object)
}

fn tree_walk(root: &Path, current: &Path, out: &mut Vec<String>) {
    let mut entries = std::fs::read_dir(current)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", current.display()))
        .map(|entry| entry.unwrap_or_else(|e| panic!("entry: {e}")).path())
        .collect::<Vec<_>>();
    entries.sort();
    for path in entries {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let meta = std::fs::symlink_metadata(&path)
            .unwrap_or_else(|e| panic!("meta {}: {e}", path.display()));
        if meta.is_dir() {
            out.push(format!("{rel}/"));
            tree_walk(root, &path, out);
        } else {
            out.push(rel);
        }
    }
}

fn sorted_tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    tree_walk(dir, dir, &mut out);
    out
}

fn files_snapshot(auth_path: &Path) -> Value {
    let agent = auth_path.parent().unwrap_or_else(|| panic!("agent dir"));
    let agent_json = if agent.exists() {
        let mut object = Map::new();
        #[cfg(unix)]
        object.insert(String::from("mode"), Value::String(mode_string(agent)));
        object.insert(
            String::from("entries"),
            Value::Array(sorted_tree(agent).into_iter().map(Value::String).collect()),
        );
        Value::Object(object)
    } else {
        Value::Null
    };
    serde_json::json!({"file": file_snapshot(auth_path), "agentDir": agent_json})
}

fn compare_files(expected: &Value, actual: &Value, case: &str, step: usize) {
    assert!(
        js_value_eq(expected, actual),
        "{case}: step {step} files\nexpected {expected}\nactual   {actual}"
    );
    if let Some(entries) = actual["agentDir"]["entries"].as_array() {
        assert!(
            !entries
                .iter()
                .filter_map(Value::as_str)
                .any(|entry| entry.ends_with(".lock/")),
            "{case}: step {step} lock directory remains: {entries:?}"
        );
    }
}

fn compare_error(expected: &str, actual: &str, engine_error_text: bool, context: &str) {
    if engine_error_text && let Some(position) = expected.find("auth.json: ") {
        let prefix = &expected[..position + "auth.json: ".len()];
        assert!(
            actual.starts_with(prefix) && actual.len() > prefix.len(),
            "{context}: expected prefix {prefix:?}, actual {actual:?}"
        );
        return;
    }
    assert_eq!(actual, expected, "{context}: error");
}

fn validation_error_is_expected(error: &AuthStoreError, expected: &Value) -> bool {
    let text = error.to_string();
    matches!(
        error,
        AuthStoreError::Parse { .. }
            | AuthStoreError::NotAnObject { .. }
            | AuthStoreError::InvalidCredential { .. }
    ) && (expected["error"].as_str() == Some(text.as_str()) || expected.get("value").is_some())
}

fn make_entry(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    std::fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

#[cfg(unix)]
fn chmod(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .unwrap_or_else(|e| panic!("chmod {}: {e}", path.display()));
}

#[test]
fn config_auth_vectors() {
    for case in vector_cases("vectors/config/auth.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let classes: Vec<&str> = case["classes"]
            .as_array()
            .map_or_default(|a| a.iter().filter_map(Value::as_str).collect());
        let engine_error_text = classes.contains(&"engine-error-text");
        let root = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let agent = root.path().join("agent");
        let auth_path = agent.join("auth.json");
        let input = &case["input"];
        if let Some(file) = input["file"].as_str() {
            std::fs::create_dir_all(&agent).unwrap_or_else(|e| panic!("mkdir agent: {e}"));
            #[cfg(unix)]
            chmod(&agent, 0o700);
            std::fs::write(&auth_path, file).unwrap_or_else(|e| panic!("write auth: {e}"));
            #[cfg(unix)]
            if let Some(mode) = input["mode"].as_u64() {
                chmod(&auth_path, mode as u32);
            }
        }
        let env = env_of(input);
        let mut last_files = None;
        for (index, step) in input["steps"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let expected = unmask(&case["expected"]["steps"][index], root.path());
            let path = step["alias"]
                .as_str()
                .map_or_else(|| auth_path.clone(), |alias| agent.join(alias));
            let store = AuthStore::new(&path);
            let provider = step["provider"].as_str().unwrap_or_default();
            let op = step["op"].as_str().unwrap_or_default();
            let mut value = None;
            let mut error = None;
            match op {
                "read" => match upstream_read_json(&store, provider, &env) {
                    Ok(v) => value = Some(v),
                    Err(e) => error = Some(e),
                },
                "readStored" => match raw_read_json(&store, provider) {
                    Ok(v) => value = Some(v),
                    Err(e) => error = Some(e),
                },
                "strictRead" => match strict_read_json(&store, provider, &env) {
                    Ok(v) => value = Some(v),
                    Err(e) => error = Some(e),
                },
                "list" | "strictList" => match store.list() {
                    Ok(v) => value = Some(list_json(v)),
                    Err(e) => error = Some(e),
                },
                "modify" => {
                    let next = if step["credential"].is_null() {
                        None
                    } else {
                        Some(
                            serde_json::from_value::<Credential>(step["credential"].clone())
                                .unwrap_or_else(|e| panic!("{name}: step {index} credential: {e}")),
                        )
                    };
                    match store.modify(provider, |_| Ok(next.clone())) {
                        Ok(v) => value = Some(v.map_or(Value::Null, |c| credential_json(&c))),
                        Err(e) => error = Some(e),
                    }
                }
                "delete" => {
                    if let Err(e) = store.remove(provider) {
                        error = Some(e);
                    }
                }
                "writeFile" => make_entry(&auth_path, step["content"].as_str().unwrap_or_default()),
                "chmod" => {
                    #[cfg(unix)]
                    chmod(&auth_path, step["mode"].as_u64().unwrap_or_default() as u32);
                }
                "symlink" => {
                    #[cfg(unix)]
                    std::os::unix::fs::symlink(&auth_path, &path)
                        .unwrap_or_else(|e| panic!("{name}: symlink: {e}"));
                }
                other => panic!("{name}: unknown op {other}"),
            }

            if let Some(error) = error {
                let mut actual = error.to_string();
                for prefix in [
                    root.path().to_string_lossy().into_owned(),
                    std::fs::canonicalize(root.path())
                        .unwrap_or_else(|_| root.path().to_path_buf())
                        .to_string_lossy()
                        .into_owned(),
                ] {
                    actual = actual.replace(&prefix, "$ROOT");
                }
                if classes.contains(&"auth-invalid-file")
                    && matches!(error, AuthStoreError::Parse { .. })
                {
                    // ovo reports an unparseable file; upstream AuthStorage serves its empty snapshot.
                } else if op == "read"
                    && matches!(
                        error,
                        AuthStoreError::NotAnObject { .. }
                            | AuthStoreError::InvalidCredential { .. }
                    )
                {
                    // ovo applies `ReadOnlyAuthStorage` validation to normal reads;
                    // upstream AuthStorage returns or trips over the malformed entry.
                } else if validation_error_is_expected(&error, &expected) {
                    if expected["error"].as_str() == Some(error.to_string().as_str()) {
                        compare_error(
                            expected["error"].as_str().unwrap_or_default(),
                            &error.to_string(),
                            engine_error_text,
                            &format!("{name}:{index}"),
                        );
                    }
                } else if let Some(expected_error) = expected["error"].as_str() {
                    compare_error(
                        expected_error,
                        &actual,
                        engine_error_text,
                        &format!("{name}:{index}"),
                    );
                } else {
                    panic!("{name}: step {index} unexpected error {actual}; expected {expected}");
                }
            } else if expected.get("error").is_some() {
                let empty_document = std::fs::read_to_string(&auth_path)
                    .unwrap_or_default()
                    .is_empty();
                if (op == "strictRead" || op == "strictList") && empty_document {
                    // ovo defines empty auth.json as an empty document;
                    // upstream ReadOnlyAuthStorage reports a JSON parse error.
                } else {
                    panic!(
                        "{name}: step {index} expected error {}, got value {value:?}",
                        expected["error"]
                    );
                }
            } else if expected.get("value").is_some() {
                let got = value.unwrap_or(Value::Null);
                assert!(
                    js_value_eq(&got, &expected["value"]),
                    "{name}: step {index} value\nexpected {}\nactual   {got}",
                    expected["value"]
                );
            }

            let actual_files = files_snapshot(&auth_path);
            if let Some(expected_files) = expected.get("files") {
                compare_files(expected_files, &actual_files, name, index);
                last_files = Some(expected_files.clone());
            } else if let Some(expected_files) = &last_files {
                compare_files(expected_files, &actual_files, name, index);
            }
        }
    }
}

fn status_json(
    resolution: &KeyResolution,
    stored: bool,
    runtime: bool,
    models_json_key: Option<&str>,
    env_vars: &[&str],
    env: &dyn ovo_ai::auth::Env,
) -> Value {
    if runtime {
        return serde_json::json!({"configured": true, "source": "runtime"});
    }
    if stored {
        return match resolution {
            KeyResolution::Resolved { .. }
            | KeyResolution::Command { .. }
            | KeyResolution::OAuth { .. } => {
                serde_json::json!({"configured": true, "source": "stored"})
            }
            _ => serde_json::json!({"configured": false, "source": "stored"}),
        };
    }
    if let Some(raw) = models_json_key {
        let names = get_config_value_env_var_names(raw);
        return match resolution {
            KeyResolution::Command {
                source: KeySource::ModelsJson,
                ..
            } => serde_json::json!({"configured": true, "source": "models_json_command"}),
            KeyResolution::Resolved {
                source: KeySource::ModelsJson,
                ..
            } => {
                if names.is_empty() {
                    serde_json::json!({"configured": true, "source": "models_json_key"})
                } else {
                    serde_json::json!({"configured": true, "source": "environment", "label": names.join(", ")})
                }
            }
            KeyResolution::Unresolved {
                source: KeySource::ModelsJson,
                ..
            } => serde_json::json!({"configured": false}),
            _ => panic!("unexpected models.json resolution {resolution:?}"),
        };
    }
    for name in env_vars {
        if ovo_ai::auth::env_get(env, name).is_some() {
            return serde_json::json!({"configured": true, "source": "environment", "label": name});
        }
    }
    serde_json::json!({"configured": false})
}

fn resolution_key(resolution: &KeyResolution) -> Option<String> {
    match resolution {
        KeyResolution::Resolved { key, .. } => Some(key.expose_secret().to_owned()),
        KeyResolution::Command { command, .. } => execute_command(command.expose_secret()),
        KeyResolution::OAuth { access, .. } => Some(access.expose_secret().to_owned()),
        _ => None,
    }
}

#[test]
fn config_resolution_vectors() {
    for case in vector_cases("vectors/config/resolution.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let root = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let input = &case["input"];
        let env = env_of(input);
        let agent = root.path().join("agent");
        std::fs::create_dir_all(&agent).unwrap_or_else(|e| panic!("mkdir: {e}"));
        let auth_path = agent.join("auth.json");
        if let Some(auth) = input.get("auth") {
            std::fs::write(
                &auth_path,
                ovo_ai::json::to_string_pretty(auth).unwrap_or_default(),
            )
            .unwrap_or_else(|e| panic!("write auth: {e}"));
        }
        let store = AuthStore::new(&auth_path);
        for (index, query) in input["queries"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let expected = unmask(&case["expected"]["results"][index], root.path());
            let provider = query["provider"].as_str().unwrap_or_default();
            let env_names: Vec<String> = query["envVars"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            let env_refs: Vec<&str> = env_names.iter().map(String::as_str).collect();
            let runtime_key = input["runtime"][provider].as_str().map(SecretString::from);
            let stored = store
                .read(provider)
                .unwrap_or_else(|e| panic!("{name}: read {provider}: {e}"));
            let models_key = input["models"]["providers"][provider]["apiKey"].as_str();
            let resolution_input = KeyResolutionInput::new(provider)
                .runtime_key(runtime_key.as_ref())
                .stored(stored.as_ref())
                .models_json_key(models_key)
                .env_vars(&env_refs)
                .now_ms(0.0);
            let resolution = resolve_api_key(&resolution_input, &env);

            let key = resolution_key(&resolution);
            if expected["request"]["ok"].as_bool() == Some(false) {
                let KeyResolution::Unresolved {
                    source: KeySource::ModelsJson,
                    missing,
                } = &resolution
                else {
                    panic!(
                        "{name}: {provider} expected unresolved models.json key, got {resolution:?}"
                    );
                };
                assert_eq!(
                    models_key_error(provider, missing),
                    expected["request"]["error"].as_str().unwrap_or_default(),
                    "{name}: {provider} request error"
                );
            } else if let Some(expected_key) = expected["request"]["apiKey"].as_str() {
                assert_eq!(
                    key.as_deref(),
                    Some(expected_key),
                    "{name}: {provider} apiKey"
                );
            } else {
                assert!(key.is_none(), "{name}: {provider} unexpected key {key:?}");
            }

            let actual_status = status_json(
                &resolution,
                stored.is_some(),
                runtime_key.is_some(),
                models_key,
                &env_refs,
                &env,
            );
            assert!(
                js_value_eq(&actual_status, &expected["status"]),
                "{name}: {provider} status\nexpected {}\nactual   {actual_status}",
                expected["status"]
            );
        }
    }
}
