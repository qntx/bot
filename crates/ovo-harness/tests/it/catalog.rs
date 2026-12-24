//! `AI-CATALOG-REMOTE`: pi-compatible provider-catalog persistence and
//! offline restoration through the harness bridge.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use ovo_ai::types::model::ModelsStoreEntry;
use ovo_config::CatalogStore;
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Value, json};

fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "hex length");
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).expect("hex byte"))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn store<'a>(
    stores: &'a mut HashMap<String, CatalogStore>,
    path: &Path,
    instance: Option<&str>,
) -> &'a CatalogStore {
    stores
        .entry(instance.unwrap_or("default").to_owned())
        .or_insert_with(|| CatalogStore::new(path))
}

fn entry_from_vector(value: &Value) -> ModelsStoreEntry {
    serde_json::from_value(value.clone()).expect("catalog entry")
}

fn project_entry(entry: Option<ModelsStoreEntry>) -> Value {
    let Some(entry) = entry else {
        return Value::Null;
    };
    let models = entry
        .models
        .iter()
        .map(|model| serde_json::to_value(model).expect("model json"))
        .collect::<Vec<_>>();
    json!({
        "models": models,
        "checkedAt": entry.checked_at,
        "lastModified": entry.last_modified,
        "etag": entry.etag,
    })
}

fn write_op(store: &CatalogStore, provider: &str, entry: &Value) -> Value {
    let entry = entry_from_vector(entry);
    if store.write(provider, &entry).is_ok() {
        json!({"ok": true})
    } else {
        json!({"error": true})
    }
}

fn parallel_writes(path: &Path, writes: &[Value]) -> Value {
    let outcomes = std::thread::scope(|scope| {
        let handles = writes
            .iter()
            .map(|write| {
                let provider = write["provider"].as_str().expect("provider").to_owned();
                let entry = entry_from_vector(&write["entry"]);
                scope.spawn(move || {
                    let store = CatalogStore::new(path);
                    store.write(&provider, &entry).is_ok()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                if handle.join().expect("catalog writer thread") {
                    json!({"ok": true})
                } else {
                    json!({"error": true})
                }
            })
            .collect::<Vec<_>>()
    });
    json!({"outcomes": outcomes})
}

fn replay_case(case: &Value, root: &Path) -> Value {
    let path = root.join("models-store.json");
    if let Some(seed) = case["input"].get("seedHex").and_then(Value::as_str) {
        fs::write(&path, unhex(seed)).expect("seed catalog");
    }
    let mut stores = HashMap::new();
    let mut ops = Vec::new();
    for op in case["input"]["ops"].as_array().expect("ops") {
        let instance = op.get("instance").and_then(Value::as_str);
        let provider = op.get("provider").and_then(Value::as_str);
        let result = match op["op"].as_str().expect("op name") {
            "read" => {
                let provider = provider.expect("provider");
                let result = store(&mut stores, &path, instance).read(provider);
                match result {
                    Ok(entry) => json!({"entry": project_entry(entry)}),
                    Err(_) => json!({"error": true}),
                }
            }
            "write" => {
                let provider = provider.expect("provider");
                write_op(store(&mut stores, &path, instance), provider, &op["entry"])
            }
            "delete" => {
                let provider = provider.expect("provider");
                if store(&mut stores, &path, instance).delete(provider).is_ok() {
                    json!({"ok": true})
                } else {
                    json!({"error": true})
                }
            }
            "parallelWrites" => parallel_writes(&path, op["writes"].as_array().expect("writes")),
            other => panic!("unknown op {other}"),
        };
        ops.push(result);
    }

    let mut actual = json!({"ops": ops});
    let bytes = fs::read(&path).ok();
    if case["input"].get("compare").and_then(Value::as_str) == Some("json") {
        actual["fileJson"] = bytes.as_deref().map_or(Value::Null, |bytes| {
            serde_json::from_slice(bytes).expect("catalog json")
        });
    } else {
        actual["fileHex"] = bytes
            .as_deref()
            .map_or(Value::Null, |bytes| json!(hex(bytes)));
    }
    actual
}

/// parity: AI-CATALOG-REMOTE
#[test]
fn catalog_store_interop() {
    let cases = vector_cases("vectors/harness/catalog.json");
    assert_eq!(cases.len(), 8);
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let temp = tempfile::tempdir().expect("tempdir");
        let actual = replay_case(case, temp.path());
        assert!(
            js_value_eq(&actual, &case["expected"]),
            "{name}\nactual:   {}\nexpected: {}",
            serde_json::to_string_pretty(&actual).expect("actual"),
            serde_json::to_string_pretty(&case["expected"]).expect("expected")
        );
    }
}

fn agent_dir_path_is_beside_models_json(root: &Path) -> PathBuf {
    ovo_config::AgentDir::new(root.join("agent")).models_store_path()
}

#[test]
fn models_store_path_is_the_pi_agent_file() {
    let temp = tempfile::tempdir().expect("tempdir");
    assert_eq!(
        agent_dir_path_is_beside_models_json(temp.path()),
        temp.path().join("agent/models-store.json")
    );
}
