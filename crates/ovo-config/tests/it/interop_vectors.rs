//! `CONFIG-INTEROP` vector replay.

// parity: CONFIG-INTEROP

use std::path::{Path, PathBuf};

use ovo_ai::auth::{ApiKeyCredential, Credential, OAuthCredential};
use ovo_ai::json::to_string_pretty;
use ovo_config::settings::{NoticeKey, PackageSource, SettingsManager};
use ovo_config::{AgentDir, AuthStore, TrustStore};
use ovo_testkit::support::{js_value_eq, vector_cases};
use secrecy::SecretString;
use serde_json::{Map, Value, json};

const SECRETS: [(&str, &str); 4] = [
    ("sk-fixture-anthropic", "<secret:ANTHROPIC>"),
    ("sk-fixture-openai", "<secret:OPENAI>"),
    ("refresh-fixture", "<secret:REFRESH>"),
    ("access-fixture", "<secret:ACCESS>"),
];

fn canonical_root(root: &Path) -> PathBuf {
    std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf())
}

fn mask_text(text: &str, root: &Path) -> String {
    let canonical = canonical_root(root).to_string_lossy().into_owned();
    let raw = root.to_string_lossy().into_owned();
    let mut out = text.replace(&canonical, "$ROOT").replace(&raw, "$ROOT");
    for (plain, marker) in SECRETS {
        out = out.replace(plain, marker);
    }
    out
}

fn mask_value(value: &Value, root: &Path) -> Value {
    match value {
        Value::String(text) => Value::String(mask_text(text, root)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| mask_value(item, root)).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (mask_text(key, root), mask_value(item, root)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn write(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    std::fs::write(path, text).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn file_snapshot(path: &Path, mode: bool, root: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut object = Map::new();
    object.insert("text".into(), Value::String(mask_text(&text, root)));
    if mode {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let permissions = std::fs::metadata(path)
                .unwrap_or_else(|e| panic!("metadata {}: {e}", path.display()))
                .permissions()
                .mode();
            object.insert(
                "mode".into(),
                Value::String(format!("{:o}", permissions & 0o777)),
            );
        }
    }
    Value::Object(object)
}

fn package_json(packages: Vec<PackageSource>) -> Value {
    Value::Array(
        packages
            .into_iter()
            .map(|package| match package {
                PackageSource::All(source) => Value::String(source),
                PackageSource::Filtered(object) => Value::Object(object),
                _ => Value::Null,
            })
            .collect(),
    )
}

fn credential_json(credential: Option<Credential>) -> Value {
    credential
        .and_then(|credential| serde_json::to_value(credential).ok())
        .unwrap_or(Value::Null)
}

fn pi_written(case: &Value) {
    let root = tempfile::tempdir().unwrap_or_else(|e| panic!("interop tempdir: {e}"));
    let agent_path = root.path().join("agent");
    let cwd = root.path().join("project");
    std::fs::create_dir_all(cwd.join(".ovo"))
        .unwrap_or_else(|e| panic!("mkdir project config: {e}"));
    std::fs::create_dir_all(root.path().join("other"))
        .unwrap_or_else(|e| panic!("mkdir other: {e}"));
    write(
        &agent_path.join("settings.json"),
        &to_string_pretty(&json!({
            "futureTopLevel": { "nested": [1, 2, 3] },
            "terminal": { "futureTerminalKnob": "x" },
        }))
        .unwrap_or_default(),
    );
    write(
        &agent_path.join("auth.json"),
        &to_string_pretty(&json!({
            "zeta": { "type": "api_key", "key": "k", "futureField": 1 },
        }))
        .unwrap_or_default(),
    );

    let agent = AgentDir::new(agent_path.clone());
    let mut settings = SettingsManager::load(&agent, &cwd, true);
    settings
        .set_default_model_and_provider("anthropic", "claude")
        .unwrap_or_else(|e| panic!("set default model: {e}"));
    settings
        .set_show_images(false)
        .unwrap_or_else(|e| panic!("set show images: {e}"));
    settings
        .set_compaction_enabled(false)
        .unwrap_or_else(|e| panic!("set compaction: {e}"));
    settings
        .set_notice(NoticeKey::CacheMisses, true)
        .unwrap_or_else(|e| panic!("set notice: {e}"));
    settings
        .set_project_packages(vec![PackageSource::All("npm:p".to_owned())])
        .unwrap_or_else(|e| panic!("set project packages: {e}"));

    let auth = AuthStore::new(&agent_path.join("auth.json"));
    auth.modify("anthropic", |_| {
        Ok(Some(Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from("sk-fixture-anthropic".to_owned())),
            env: None,
        })))
    })
    .unwrap_or_else(|e| panic!("modify anthropic: {e}"));
    let codex: Credential = ovo_ai::json::from_str(
        r#"{"type":"oauth","refresh":"refresh-fixture","access":"access-fixture","expires":1730000000000,"futureOauthField":"kept"}"#,
    )
    .unwrap_or_else(|e| panic!("codex credential: {e}"));
    auth.modify("openai-codex", |_| Ok(Some(codex)))
        .unwrap_or_else(|e| panic!("modify codex: {e}"));

    let trust = TrustStore::new(&agent);
    trust
        .set(&cwd, Some(true))
        .unwrap_or_else(|e| panic!("trust project: {e}"));
    trust
        .set(&root.path().join("other"), Some(false))
        .unwrap_or_else(|e| panic!("trust other: {e}"));

    let fresh = SettingsManager::load(&agent, &cwd, true);
    let compaction = fresh
        .compaction_settings(None)
        .unwrap_or_else(|e| panic!("compaction settings: {e}"));
    let notices = fresh.notices();
    let credentials = auth
        .list()
        .unwrap_or_else(|e| panic!("list credentials: {e}"))
        .into_iter()
        .map(|credential| json!({"providerId": credential.provider_id, "type": credential.type_}))
        .collect::<Vec<_>>();
    let view = json!({
        "settings": fresh.settings(),
        "compactionSettings": {
            "enabled": compaction.enabled,
            "reserveTokens": compaction.reserve_tokens,
            "keepRecentTokens": compaction.keep_recent_tokens,
        },
        "showImages": fresh.show_images(),
        "notices": {
            "cacheMisses": notices.cache_misses,
            "cacheWarming": notices.cache_warming,
            "compactionCosts": notices.compaction_costs,
            "reasoningDrops": notices.reasoning_drops,
        },
        "packages": package_json(fresh.packages()),
        "credentials": credentials,
        "anthropic": credential_json(auth.read("anthropic").unwrap_or_else(|e| panic!("read anthropic: {e}"))),
        "codex": credential_json(auth.read("openai-codex").unwrap_or_else(|e| panic!("read codex: {e}"))),
        "trustProject": trust.get(&cwd).unwrap_or_else(|e| panic!("get project trust: {e}")),
        "trustOther": trust.get(&root.path().join("other")).unwrap_or_else(|e| panic!("get other trust: {e}")),
    });

    let files = json!({
        "agent/settings.json": file_snapshot(&agent_path.join("settings.json"), false, root.path()),
        "agent/auth.json": file_snapshot(&agent_path.join("auth.json"), true, root.path()),
        "agent/trust.json": file_snapshot(&agent_path.join("trust.json"), false, root.path()),
        "project/.ovo/settings.json": file_snapshot(&cwd.join(".ovo/settings.json"), false, root.path()),
    });
    let actual = mask_value(&json!({ "files": files, "view": view }), root.path());
    let mut expected = case["expected"].clone();
    if let Some(files) = expected
        .get_mut("files")
        .and_then(Value::as_object_mut)
        .and_then(|files| files.shift_remove("project/.pi/settings.json"))
    {
        expected["files"]
            .as_object_mut()
            .unwrap_or_else(|| panic!("expected files is not an object"))
            .insert("project/.ovo/settings.json".into(), files);
    }
    assert!(
        js_value_eq(&actual, &expected),
        "interop differs\nactual: {actual}\nexpected: {expected}"
    );
}

fn write_fixture_tree(root: &Path) -> [(&'static str, String); 4] {
    let agent_path = root.join("agent");
    let cwd = root.join("project");
    std::fs::create_dir_all(cwd.join(".ovo"))
        .unwrap_or_else(|e| panic!("fixture mkdir project: {e}"));
    write(
        &agent_path.join("settings.json"),
        &to_string_pretty(&json!({
            "futureOvoKey": { "nested": [1, 2] },
            "terminal": { "futureOvoTerminalKey": "kept" },
        }))
        .unwrap_or_default(),
    );
    let agent = AgentDir::new(agent_path.clone());
    let mut settings = SettingsManager::load(&agent, &cwd, true);
    settings
        .set_default_model_and_provider("anthropic", "claude")
        .unwrap_or_else(|e| panic!("fixture model: {e}"));
    settings
        .set_compaction_enabled(false)
        .unwrap_or_else(|e| panic!("fixture compaction: {e}"));
    settings
        .set_notice(NoticeKey::CacheMisses, true)
        .unwrap_or_else(|e| panic!("fixture notice: {e}"));
    settings
        .set_project_skill_paths(vec!["./ovo-skill".to_owned()])
        .unwrap_or_else(|e| panic!("fixture skills: {e}"));

    let auth = AuthStore::new(&agent_path.join("auth.json"));
    auth.set(
        "anthropic",
        Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from("sk-fixture-anthropic".to_owned())),
            env: None,
        }),
    )
    .unwrap_or_else(|e| panic!("fixture auth api key: {e}"));
    let mut extra = Map::new();
    extra.insert("futureOvoAuthField".into(), json!({"kept": true}));
    auth.set(
        "openai-codex",
        Credential::OAuth(OAuthCredential {
            access: SecretString::from("access-fixture".to_owned()),
            refresh: SecretString::from("refresh-fixture".to_owned()),
            expires: 1_730_000_000_000.0,
            extra,
            key_order: Vec::new(),
        }),
    )
    .unwrap_or_else(|e| panic!("fixture auth oauth: {e}"));
    TrustStore::new(&agent)
        .set(&cwd, Some(true))
        .unwrap_or_else(|e| panic!("fixture trust: {e}"));

    [
        ("agent/settings.json", agent_path.join("settings.json")),
        ("agent/auth.json", agent_path.join("auth.json")),
        ("agent/trust.json", agent_path.join("trust.json")),
        ("project/.ovo/settings.json", cwd.join(".ovo/settings.json")),
    ]
    .into_iter()
    .map(|(name, path)| {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("fixture read {}: {e}", path.display()));
        (name, mask_text(&text, root))
    })
    .collect::<Vec<_>>()
    .try_into()
    .unwrap_or_else(|_| panic!("fixture count"))
}

fn install_masked_files(root: &Path, files: &Map<String, Value>, pi_project: bool) {
    for (name, content) in files {
        let text = content.as_str().unwrap_or_default();
        let canonical = canonical_root(root).to_string_lossy().into_owned();
        let name = if pi_project {
            name.replace("project/.pi/", "project/.ovo/")
        } else {
            name.clone()
        };
        let text = if name == "agent/trust.json" {
            text.replace("$ROOT/later", &root.join("later").to_string_lossy())
                .replace("$ROOT", &canonical)
        } else {
            text.replace("$ROOT", &canonical)
        };
        write(&root.join(name), &text);
    }
}

fn assert_json_contains(actual: &Value, expected: &Value, label: &str) {
    match (actual, expected) {
        (Value::Object(actual), Value::Object(expected)) => {
            for (key, value) in expected {
                assert_json_contains(
                    actual.get(key).unwrap_or(&Value::Null),
                    value,
                    &format!("{label}.{key}"),
                );
            }
        }
        (Value::Array(actual), Value::Array(expected)) => {
            assert_eq!(actual, expected, "{label}");
        }
        _ => assert_eq!(actual, expected, "{label}"),
    }
}

fn ovo_written(case: &Value) {
    let root = tempfile::tempdir().unwrap_or_else(|e| panic!("ovo interop tempdir: {e}"));
    install_masked_files(
        root.path(),
        case["input"]["files"].as_object().unwrap(),
        false,
    );
    let agent_path = root.path().join("agent");
    let cwd = root.path().join("project");
    let agent = AgentDir::new(agent_path.clone());
    let settings = SettingsManager::load(&agent, &cwd, true);
    let auth = AuthStore::new(&agent_path.join("auth.json"));
    let trust = TrustStore::new(&agent);
    let compaction = settings
        .compaction_settings(None)
        .unwrap_or_else(|e| panic!("ovo compaction: {e}"));
    let notices = settings.notices();
    let credentials = auth
        .list()
        .unwrap_or_else(|e| panic!("ovo credentials: {e}"))
        .into_iter()
        .map(|credential| json!({"providerId": credential.provider_id, "type": credential.type_}))
        .collect::<Vec<_>>();
    let view = json!({
        "settings": settings.settings(),
        "defaultModel": settings.default_model(),
        "compactionSettings": {
            "enabled": compaction.enabled,
            "reserveTokens": compaction.reserve_tokens,
            "keepRecentTokens": compaction.keep_recent_tokens,
        },
        "notices": {
            "cacheMisses": notices.cache_misses,
            "cacheWarming": notices.cache_warming,
            "compactionCosts": notices.compaction_costs,
            "reasoningDrops": notices.reasoning_drops,
        },
        "credentials": credentials,
        "anthropic": credential_json(auth.read("anthropic").unwrap_or_else(|e| panic!("ovo anthropic: {e}"))),
        "trustProject": trust.get(&cwd).unwrap_or_else(|e| panic!("ovo trust: {e}")),
    });
    let actual_view = mask_value(&view, root.path());
    assert!(
        js_value_eq(&actual_view, &case["expected"]["view"]),
        "ovo view differs\nactual: {actual_view}\nexpected: {}",
        case["expected"]["view"]
    );

    let after = &case["expected"]["after"];
    for (name, snapshot) in after.as_object().unwrap() {
        let text = snapshot["text"].as_str().unwrap_or_default();
        let parsed: Value =
            ovo_ai::json::from_str(text).unwrap_or_else(|e| panic!("after {name}: {e}"));
        if name == "agent/settings.json" {
            assert_json_contains(
                &parsed,
                &json!({"futureOvoKey": {"nested": [1, 2]}, "terminal": {"futureOvoTerminalKey": "kept"}}),
                "settings",
            );
        }
        if name == "agent/auth.json" {
            assert_json_contains(
                &parsed,
                &json!({"openai-codex": {"futureOvoAuthField": {"kept": true}}}),
                "auth",
            );
        }
    }

    // ovo reads pi's project settings through ovo's `.ovo` directory name; the
    // recorded bytes themselves are pi's `.pi` file.
    let after_root = tempfile::tempdir().unwrap_or_else(|e| panic!("after tempdir: {e}"));
    let after_files = after
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, snapshot)| (name.clone(), snapshot["text"].clone()))
        .collect::<Map<_, _>>();
    install_masked_files(after_root.path(), &after_files, true);
    let after_agent = AgentDir::new(after_root.path().join("agent"));
    let after_cwd = after_root.path().join("project");
    let after_settings = SettingsManager::load(&after_agent, &after_cwd, true);
    assert_eq!(
        after_settings.theme(),
        Some("pi-theme".to_owned()),
        "ovo reads pi theme"
    );
    assert_eq!(
        after_settings.skill_paths(),
        vec!["./pi-skill".to_owned()],
        "ovo reads pi skills"
    );
    let after_auth = AuthStore::new(&after_root.path().join("agent/auth.json"));
    let openai = after_auth
        .read("openai")
        .unwrap_or_else(|e| panic!("read pi openai: {e}"));
    assert!(
        matches!(openai, Some(Credential::ApiKey(_))),
        "ovo reads pi openai credential"
    );
    let after_trust = TrustStore::new(&after_agent);
    assert_eq!(
        after_trust
            .get(&after_root.path().join("later"))
            .unwrap_or_else(|e| panic!("read pi trust: {e}")),
        Some(true),
        "ovo reads pi trust"
    );
}

#[test]
fn ovo_written_fixtures_are_current() {
    let root = tempfile::tempdir().unwrap_or_else(|e| panic!("fixture tempdir: {e}"));
    let written = write_fixture_tree(root.path());
    let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ovo-written");
    if std::env::var_os("OVO_UPDATE_FIXTURES").is_some() {
        for (name, text) in written {
            write(&fixture_root.join(name), &text);
        }
        return;
    }
    for (name, text) in written {
        let path = fixture_root.join(name);
        let committed = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read fixture {}: {e}", path.display()));
        assert_eq!(committed, text, "{name}: run with OVO_UPDATE_FIXTURES=1");
    }
}

#[test]
fn config_interop_vectors() {
    for case in vector_cases("vectors/config/interop.json") {
        match case["name"].as_str().unwrap_or_default() {
            "pi-written/view" => pi_written(&case),
            "ovo-written/pi-view-and-pi-writes" => ovo_written(&case),
            other => panic!("unsupported interop vector {other}"),
        }
    }
}
