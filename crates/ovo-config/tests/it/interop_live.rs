//! Live interop with the upstream TypeScript config stores.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ovo_ai::auth::{Credential, OAuthCredential};
use ovo_config::settings::{NoticeKey, SettingsManager};
use ovo_config::{AgentDir, AuthStore, TrustStore};
use secrecy::SecretString;
use serde_json::{Map, Value, json};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|e| panic!("repo root: {e}"))
}

fn node_available(root: &Path) -> bool {
    root.join("node_modules/@earendil-works/pi-coding-agent/package.json")
        .exists()
        && Command::new("node")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
}

#[allow(clippy::print_stdout, reason = "skip lines are test diagnostics")]
fn require_node(root: &Path) -> bool {
    if node_available(root) {
        return true;
    }
    assert!(
        std::env::var_os("OVO_REQUIRE_NODE").is_none(),
        "node or node_modules/@earendil-works/pi-coding-agent is missing"
    );
    println!("skipping live interop: node or @earendil-works/pi-coding-agent is missing");
    false
}

fn driver(cmd: &str, args: Value) -> Value {
    let root = repo_root();
    let output = Command::new("node")
        .arg("scripts/parity/config-driver.ts")
        .arg(cmd)
        .arg(args.to_string())
        .current_dir(&root)
        .output()
        .unwrap_or_else(|e| panic!("driver {cmd}: {e}"));
    assert_driver_success(cmd, &output);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().last().unwrap_or_default();
    ovo_ai::json::from_str(line).unwrap_or_else(|e| panic!("driver {cmd} json {line}: {e}"))
}

fn assert_driver_success(cmd: &str, output: &Output) {
    assert!(
        output.status.success(),
        "driver {cmd} failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn oauth(provider_order_access_first: bool) -> Credential {
    let key_order = if provider_order_access_first {
        Vec::new()
    } else {
        ["type", "refresh", "access", "expires", "futureField"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    };
    let mut extra = Map::new();
    extra.insert("futureField".into(), json!({"kept": true}));
    Credential::OAuth(OAuthCredential {
        access: SecretString::from("access-live".to_owned()),
        refresh: SecretString::from("refresh-live".to_owned()),
        expires: 1_730_000_000_000.0,
        extra,
        key_order,
    })
}

#[test]
fn live_alternating_settings_writers_preserve_unknown_keys() {
    let root = repo_root();
    if !require_node(&root) {
        return;
    }
    let temp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let agent_path = temp.path().join("agent");
    let cwd = temp.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap_or_else(|e| panic!("mkdir agent: {e}"));
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir cwd: {e}"));
    std::fs::write(
        agent_path.join("settings.json"),
        "{\n  \"unknownLive\": {\"kept\": [1]},\n  \"terminal\": {\"unknownNested\": true}\n}",
    )
    .unwrap_or_else(|e| panic!("seed settings: {e}"));
    let pi_write = |name, args: Value| {
        driver(
            "settings-write",
            json!({"cwd": cwd, "agentDir": agent_path, "ops": [{"name": name, "args": args}]}),
        )
    };
    let first = pi_write("setTheme", json!(["pi-theme"]));
    assert!(first["errors"].as_array().unwrap().is_empty(), "{first}");
    let agent = AgentDir::new(agent_path.clone());
    let mut ovo = SettingsManager::load(&agent, &cwd, true);
    ovo.set_notice(NoticeKey::CacheWarming, true).unwrap();
    let second = pi_write("setNotice", json!(["compactionCosts", true]));
    assert!(second["errors"].as_array().unwrap().is_empty(), "{second}");
    ovo.set_notice(NoticeKey::ReasoningDrops, true).unwrap();

    let pi = driver("settings-read", json!({"cwd": cwd, "agentDir": agent_path}));
    let ovo = SettingsManager::load(&agent, &cwd, true);
    for settings in [
        pi["settings"].clone(),
        Value::Object(ovo.settings().clone()),
    ] {
        assert_eq!(settings["unknownLive"], json!({"kept": [1]}));
        assert_eq!(settings["terminal"]["unknownNested"], json!(true));
        assert_eq!(settings["theme"], json!("pi-theme"));
        assert_eq!(settings["notices"]["cacheWarming"], json!(true));
        assert_eq!(settings["notices"]["compactionCosts"], json!(true));
        assert_eq!(settings["notices"]["reasoningDrops"], json!(true));
    }
}

#[test]
fn live_alternating_auth_and_trust_writers() {
    let root = repo_root();
    if !require_node(&root) {
        return;
    }
    let temp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let agent_path = temp.path().join("agent");
    let cwd = temp.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    let auth_path = agent_path.join("auth.json");
    let pi_credential = json!({"type":"oauth","access":"pi-access","refresh":"pi-refresh","expires":1_730_000_000_000_u64,"piFuture":1});
    let auth = AuthStore::new(&auth_path);
    for (provider, credential, ovo_provider, ovo_credential) in [
        ("pi-a", pi_credential.clone(), "ovo-b", oauth(true)),
        ("pi-c", pi_credential, "ovo-d", oauth(false)),
    ] {
        let result = driver(
            "auth-modify",
            json!({"authPath": auth_path, "provider": provider, "credential": credential}),
        );
        assert_eq!(result, json!({"ok": true}));
        auth.set(ovo_provider, ovo_credential).unwrap();
    }
    let pi = driver(
        "auth-read",
        json!({"authPath": auth_path, "providers": ["pi-a", "ovo-b", "pi-c", "ovo-d"]}),
    );
    assert_eq!(pi["pi-a"]["piFuture"], json!(1));
    assert_eq!(pi["pi-c"]["piFuture"], json!(1));
    assert_eq!(pi["ovo-b"]["futureField"], json!({"kept": true}));
    assert_eq!(pi["ovo-d"]["futureField"], json!({"kept": true}));
    for provider in ["pi-a", "ovo-b", "pi-c", "ovo-d"] {
        assert!(auth.read(provider).unwrap().is_some(), "{provider}");
    }

    let agent = AgentDir::new(agent_path.clone());
    let trust = TrustStore::new(&agent);
    for (pi_suffix, decision, ovo_suffix) in [("pi-a", true, "ovo-b"), ("pi-c", false, "ovo-d")] {
        let path = temp.path().join(pi_suffix);
        std::fs::create_dir_all(&path).unwrap();
        let result = driver(
            "trust-set",
            json!({"agentDir": agent_path, "cwd": path, "decision": decision}),
        );
        assert_eq!(result, json!({"ok": true}));
        let path = temp.path().join(ovo_suffix);
        std::fs::create_dir_all(&path).unwrap();
        trust.set(&path, Some(true)).unwrap();
    }
    for suffix in ["pi-a", "pi-c", "ovo-b", "ovo-d"] {
        let path = temp.path().join(suffix);
        assert!(trust.get(&path).unwrap().is_some(), "{suffix}");
        let pi = driver("trust-get", json!({"agentDir": agent_path, "cwd": path}));
        assert!(pi["decision"].is_boolean(), "{suffix}: {pi}");
    }
}
