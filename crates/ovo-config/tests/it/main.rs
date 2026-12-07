//! Integration tests for `ovo-config`, kept in a single binary.

#![allow(
    unused_crate_dependencies,
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::tests_outside_test_module,
    reason = "integration tests use only part of the dependency set and fail by panicking"
)]

use ovo_config::{AgentDir, CONFIG_DIR_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR};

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
