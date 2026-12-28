//! Crash, permission, and property robustness tests.

use std::path::Path;
use std::process::{Command, Stdio};

use ovo_ai::auth::{ApiKeyCredential, Credential};
use ovo_config::settings::SettingsManager;
use ovo_config::{AgentDir, AuthStore, TrustStore};
use proptest::prelude::*;
use secrecy::SecretString;
use serde_json::{Map, Value, json};

fn write_settings_pair(agent: &AgentDir, cwd: &Path, theme: &str) {
    let mut settings = SettingsManager::load(agent, cwd, true);
    settings.set_theme(theme).unwrap();
}

fn child_writer() -> ! {
    let root = std::env::var("OVO_CRASH_ROOT").unwrap();
    let root = Path::new(&root);
    let agent = AgentDir::new(root.join("agent"));
    let cwd = root.join("project");
    let auth = AuthStore::new(&root.join("agent/auth.json"));
    loop {
        for theme in ["crash-a", "crash-b"] {
            write_settings_pair(&agent, &cwd, theme);
            auth.set(
                "crash",
                Credential::ApiKey(ApiKeyCredential {
                    key: Some(SecretString::from(format!(
                        "{theme}-{}",
                        "x".repeat(20_000)
                    ))),
                    env: None,
                }),
            )
            .unwrap();
        }
    }
}

fn has_extension(name: &str, extension: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|found| found.eq_ignore_ascii_case(extension))
}

fn entries(dir: &Path) -> Vec<String> {
    let mut entries = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    entries.sort();
    entries
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "deterministic kill points require synchronous timing"
)]
fn killed_writers_never_leave_torn_settings_or_auth_files() {
    if std::env::var_os("OVO_CRASH_CHILD").is_some() {
        child_writer();
    }
    let exe = std::env::current_exe().unwrap();
    let mut tmp_files = 0_u32;
    let mut lock_dirs = 0_u32;
    let mut seed = 0x853c_49e6_748f_ea9b_u64;
    for round in 0..30 {
        let temp = tempfile::tempdir().unwrap();
        let agent_path = temp.path().join("agent");
        let cwd = temp.path().join("project");
        std::fs::create_dir_all(&agent_path).unwrap();
        std::fs::create_dir_all(&cwd).unwrap();
        let pad = "x".repeat(20_000);
        std::fs::write(
            agent_path.join("settings.json"),
            ovo_ai::json::to_string_pretty(&json!({"pad": pad, "theme": "crash-b"})).unwrap(),
        )
        .unwrap();
        std::fs::write(
            agent_path.join("auth.json"),
            ovo_ai::json::to_string_pretty(&json!({"crash": {"type":"api_key","key": format!("crash-b-{}", "x".repeat(20_000))}})).unwrap(),
        )
        .unwrap();
        let mut child = Command::new(&exe)
            .arg("robustness::killed_writers_never_leave_torn_settings_or_auth_files")
            .arg("--exact")
            .env("OVO_CRASH_CHILD", "1")
            .env("OVO_CRASH_ROOT", temp.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        std::thread::sleep(std::time::Duration::from_micros(seed % 8_000));
        child.kill().unwrap();
        child.wait().unwrap();

        let settings_text = std::fs::read_to_string(agent_path.join("settings.json")).unwrap();
        let settings: Value = ovo_ai::json::from_str(&settings_text).unwrap();
        assert_eq!(settings["pad"], json!(pad));
        let settings_a = json!({"pad": pad, "theme": "crash-a"});
        let settings_b = json!({"pad": pad, "theme": "crash-b"});
        assert!(
            settings == settings_a || settings == settings_b,
            "round {round}: {settings}"
        );
        let auth_text = std::fs::read_to_string(agent_path.join("auth.json")).unwrap();
        let auth: Value = ovo_ai::json::from_str(&auth_text).unwrap();
        let auth_a =
            json!({"crash": {"type":"api_key","key": format!("crash-a-{}", "x".repeat(20_000))}});
        let auth_b =
            json!({"crash": {"type":"api_key","key": format!("crash-b-{}", "x".repeat(20_000))}});
        assert!(auth == auth_a || auth == auth_b, "round {round}: {auth}");
        let names = entries(&agent_path);
        tmp_files += names
            .iter()
            .filter(|name| name.starts_with('.') && has_extension(name, "tmp"))
            .count() as u32;
        lock_dirs += names
            .iter()
            .filter(|name| has_extension(name, "lock"))
            .count() as u32;
        for name in names {
            assert!(
                matches!(name.as_str(), "settings.json" | "auth.json")
                    || (name.starts_with('.') && has_extension(&name, "tmp"))
                    || has_extension(&name, "lock"),
                "unexpected entry {name}"
            );
        }
    }
    println!("crash rounds: 30, leftover tmp files: {tmp_files}, leftover lock dirs: {lock_dirs}");
}

#[cfg(unix)]
#[test]
fn settings_tighten_existing_modes_and_trust_preserves_them() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let agent_path = temp.path().join("agent");
    let cwd = temp.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    let settings_path = agent_path.join("settings.json");
    let trust_path = agent_path.join("trust.json");
    for path in [&settings_path, &trust_path] {
        std::fs::write(path, "{}").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    let agent = AgentDir::new(agent_path);
    let mut settings = SettingsManager::load(&agent, &cwd, true);
    settings.set_theme("mode-test").unwrap();
    TrustStore::new(&agent).set(&cwd, Some(true)).unwrap();
    for (path, expected) in [(&settings_path, 0o600), (&trust_path, 0o640)] {
        assert_eq!(
            std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
            expected
        );
    }
}

proptest! {
    #[test]
    fn settings_setter_sequences_match_a_map_model(
        ops in proptest::collection::vec((0u8..6, "[a-z0-9]{0,10}", any::<bool>()), 1..12)
    ) {
        let temp = tempfile::tempdir().unwrap();
        let agent_path = temp.path().join("agent");
        let cwd = temp.path().join("project");
        std::fs::create_dir_all(&agent_path).unwrap();
        std::fs::create_dir_all(&cwd).unwrap();
        let mut model = Map::new();
        model.insert("unknownTop".into(), json!({"kept": [1, 2]}));
        model.insert("compaction".into(), json!({"unknownNested": true}));
        model.insert("retry".into(), json!({"unknownNested": true}));
        std::fs::write(
            agent_path.join("settings.json"),
            ovo_ai::json::to_string_pretty(&Value::Object(model.clone())).unwrap(),
        )
        .unwrap();
        let agent = AgentDir::new(agent_path.clone());
        let mut settings = SettingsManager::load(&agent, &cwd, true);
        for (choice, text, boolean) in ops {
            match choice {
                0 => {
                    settings.set_theme(&text).unwrap();
                    model.insert("theme".into(), json!(text));
                }
                1 => {
                    settings.set_default_provider(&text).unwrap();
                    model.insert("defaultProvider".into(), json!(text));
                }
                2 => {
                    settings.set_default_model(&text).unwrap();
                    model.insert("defaultModel".into(), json!(text));
                }
                3 => {
                    settings.set_compaction_enabled(boolean).unwrap();
                    model["compaction"]["enabled"] = json!(boolean);
                }
                4 => {
                    settings.set_retry_enabled(boolean).unwrap();
                    model["retry"]["enabled"] = json!(boolean);
                }
                _ => {
                    settings.set_hide_thinking_block(boolean).unwrap();
                    model.insert("hideThinkingBlock".into(), json!(boolean));
                }
            }
            let actual: Value = ovo_ai::json::from_str(
                &std::fs::read_to_string(agent_path.join("settings.json")).unwrap(),
            )
            .unwrap();
            prop_assert_eq!(actual, Value::Object(model.clone()));
        }
    }

    #[test]
    fn auth_set_remove_sequences_match_a_map_model(ops in proptest::collection::vec((0u8..8, any::<bool>(), proptest::option::of("[a-z0-9]{0,12}")), 0..32)) {
        let temp = tempfile::tempdir().unwrap();
        let store = AuthStore::new(&temp.path().join("agent/auth.json"));
        let mut model = Map::new();
        for (provider, write, key) in ops {
            let provider = format!("p{provider}");
            if write {
                let key = key.filter(|key| !key.is_empty());
                store.set(&provider, Credential::ApiKey(ApiKeyCredential {
                    key: key.clone().map(SecretString::from),
                    env: None,
                })).unwrap();
                let mut entry = Map::new();
                entry.insert("type".into(), json!("api_key"));
                if let Some(key) = key {
                    entry.insert("key".into(), json!(key));
                }
                model.insert(provider, Value::Object(entry));
            } else {
                store.remove(&provider).unwrap();
                model.shift_remove(&provider);
            }
            let actual: Value = ovo_ai::json::from_str(&std::fs::read_to_string(temp.path().join("agent/auth.json")).unwrap()).unwrap();
            prop_assert_eq!(actual, Value::Object(model.clone()));
        }
    }

    #[test]
    fn trust_set_many_matches_a_sorted_model(rounds in proptest::collection::vec(proptest::collection::vec((0u8..6, proptest::option::of(any::<bool>())), 1..6), 0..12)) {
        let temp = tempfile::tempdir().unwrap();
        let agent_path = temp.path().join("agent");
        std::fs::create_dir_all(&agent_path).unwrap();
        let store = TrustStore::new(&AgentDir::new(agent_path.clone()));
        let mut model = Map::new();
        for round in rounds {
            let updates = round.iter().map(|(index, decision)| {
                let path = temp.path().join(format!("p{index}"));
                std::fs::create_dir_all(&path).unwrap();
                ovo_config::trust::TrustUpdate::new(path, *decision)
            }).collect::<Vec<_>>();
            store.set_many(&updates).unwrap();
            for update in &updates {
                let key = std::fs::canonicalize(&update.path).unwrap().to_string_lossy().into_owned();
                match update.decision {
                    Some(decision) => { model.insert(key, json!(decision)); }
                    None => { model.shift_remove(&key); }
                }
            }
            let actual: Value = ovo_ai::json::from_str(&std::fs::read_to_string(agent_path.join("trust.json")).unwrap()).unwrap();
            prop_assert_eq!(actual, Value::Object(model.clone()));
        }
    }
}
