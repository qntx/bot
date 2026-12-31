//! Integration tests for `ovo-config`, kept in a single binary.

#![allow(
    unused_crate_dependencies,
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::tests_outside_test_module,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::excessive_nesting,
    clippy::if_not_else,
    clippy::indexing_slicing,
    clippy::ignored_unit_patterns,
    clippy::let_underscore_must_use,
    clippy::many_single_char_names,
    clippy::map_unwrap_or,
    clippy::match_same_arms,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_value,
    clippy::panic_in_result_fn,
    clippy::possible_missing_else,
    clippy::semicolon_if_nothing_returned,
    clippy::shadow_unrelated,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "vector replay tests use only part of the dependency set, index fixed-shape case tables, and fail by panicking"
)]

use std::path::{Path, PathBuf};

use ovo_config::auth::AuthStoreError;
use ovo_config::{AgentDir, CONFIG_DIR_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR, LockError};
use serde_json::Value;

mod auth_ai_vectors;
mod auth_vectors;
mod interop_live;
mod interop_vectors;
mod keybindings_vectors;
mod mcp;
mod mcp_vectors;
mod models_overlay;
mod models_vectors;
mod paths_vectors;
mod robustness;
mod settings_migrate;
mod settings_vectors;
mod trust_vectors;

pub(crate) fn make_entry(path: &Path, content: &str) {
    if path.as_os_str().to_string_lossy().ends_with('/') {
        std::fs::create_dir_all(path).unwrap_or_else(|e| panic!("mkdir {}: {e}", path.display()));
        return;
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    std::fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

pub(crate) fn canonical_root(root: &Path) -> PathBuf {
    std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf())
}

pub(crate) fn mask_text(text: &str, root: &Path) -> String {
    let canonical = canonical_root(root).to_string_lossy().into_owned();
    let raw = root.to_string_lossy().into_owned();
    text.replace(&canonical, "$ROOT").replace(&raw, "$ROOT")
}

pub(crate) fn mask_value_with(value: &Value, mask: &impl Fn(&str) -> String) -> Value {
    match value {
        Value::String(text) => Value::String(mask(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| mask_value_with(item, mask))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (mask(key), mask_value_with(item, mask)))
                .collect(),
        ),
        other => other.clone(),
    }
}

pub(crate) fn mask_value(value: &Value, root: &Path) -> Value {
    mask_value_with(value, &|text| mask_text(text, root))
}

pub(crate) fn tree(dir: &Path) -> Value {
    fn walk(base: &Path, current: &Path, out: &mut Vec<String>) {
        let mut entries = std::fs::read_dir(current)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", current.display()))
            .map(|entry| entry.unwrap_or_else(|e| panic!("entry: {e}")))
            .collect::<Vec<_>>();
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let rel = path
                .strip_prefix(base)
                .unwrap_or(path.as_path())
                .to_string_lossy()
                .replace('\\', "/");
            let meta = std::fs::symlink_metadata(&path)
                .unwrap_or_else(|e| panic!("meta {}: {e}", path.display()));
            if meta.is_dir() {
                out.push(format!("{rel}/"));
                walk(base, &path, out);
            } else {
                out.push(rel);
            }
        }
    }
    if !dir.exists() {
        return Value::Null;
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    Value::Array(out.into_iter().map(Value::String).collect())
}

#[test]
fn lock_error_lost_is_publicly_matchable() {
    let temp = tempfile::tempdir().expect("temp dir");
    let path = temp.path().join("auth.json");
    std::fs::write(&path, "not json").expect("write malformed auth");
    let store = ovo_config::AuthStore::new(&path);
    let error = store.read("provider").expect_err("malformed auth");
    assert!(!matches!(
        error,
        AuthStoreError::Lock {
            source: LockError::Lost { .. },
            ..
        }
    ));
}

#[test]
fn agent_dir_round_trips_through_a_temp_home() {
    let temp = tempfile::tempdir().expect("temp dir");
    let home = temp.path().join("home");
    let dir = AgentDir::resolve(None, &home);
    assert_eq!(dir.path(), home.join(CONFIG_DIR_NAME).join("agent"));
    assert!(dir.uses_default(&home));
    assert_eq!(dir.settings_path(), dir.path().join("settings.json"));
    assert_eq!(ENV_AGENT_DIR, "OVO_CODING_AGENT_DIR");
    assert_eq!(ENV_SESSION_DIR, "OVO_CODING_AGENT_SESSION_DIR");
}
