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

use ovo_config::auth::AuthStoreError;
use ovo_config::{AgentDir, CONFIG_DIR_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR, LockError};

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
