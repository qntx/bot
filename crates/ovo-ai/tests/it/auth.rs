//! Auth data and config-value vector tests.
//!
//! parity: AI-AUTH-APIKEY — `get_env_api_key`/`find_env_keys` replay
//! `env-api-keys.js` (dist); config-value cases replay the vendored
//! `resolve-config-value.ts` (stub-shimmed imports — real bodies).
//! parity: AI-AUTH-STORE — runtime credential overlay ownership remains here;
//! file vectors replay in ovo-config.

use std::collections::HashMap;
use std::pin::Pin;

use ovo_ai::auth::config_value::{is_command_config_value, parse_config_value_template};
use ovo_ai::auth::env::MapEnv;
#[cfg(feature = "runtime")]
use ovo_ai::auth::resolve::{find_env_keys, get_env_api_key};
use ovo_ai::auth::types::{ApiKeyCredential, Credential};
use ovo_testkit::support::vector_cases;
use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;

fn env_of(case: &Value) -> MapEnv {
    let map: HashMap<String, String> = case["env"].as_object().map_or_default(|o| {
        o.iter()
            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
            .collect()
    });
    MapEnv::new(map)
}

#[cfg(feature = "runtime")]
#[test]
fn auth_apikey_vectors() {
    for case in vector_cases("vectors/ai/auth-apikey.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let provider = case["provider"].as_str().unwrap_or_default();
        let env = env_of(&case);
        let found = find_env_keys(provider, &env);
        let key = get_env_api_key(provider, &env);
        let expected = &case["expected"];
        let expected_found: Vec<String> = expected["found"].as_array().map_or_default(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
        assert_eq!(found, expected_found, "{name}: found");
        assert_eq!(
            key,
            expected["key"].as_str().map(str::to_owned),
            "{name}: key"
        );
    }
}

#[test]
fn auth_config_vectors() {
    for case in vector_cases("vectors/ai/auth-config.json") {
        let name = case["name"].as_str().unwrap_or_default();
        let config = case["config"].as_str().unwrap_or_default();
        let env = env_of(&case);
        let expected = &case["expected"];
        assert_eq!(
            is_command_config_value(config),
            expected["is_command"].as_bool().unwrap_or_default(),
            "{name}: is_command"
        );
        assert_eq!(
            ovo_ai::auth::config_value::get_config_value_env_var_name(config),
            expected["env_var_name"].as_str().map(str::to_owned),
            "{name}: env_var_name"
        );
        let names = ovo_ai::auth::config_value::get_config_value_env_var_names(config);
        let expected_names: Vec<String> =
            expected["env_var_names"].as_array().map_or_default(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            });
        assert_eq!(names, expected_names, "{name}: env_var_names");
        let missing =
            ovo_ai::auth::config_value::get_missing_config_value_env_var_names(config, &env);
        let expected_missing: Vec<String> = expected["missing"].as_array().map_or_default(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
        assert_eq!(missing, expected_missing, "{name}: missing");
        assert_eq!(
            ovo_ai::auth::config_value::is_config_value_configured(config, &env),
            expected["configured"].as_bool().unwrap_or_default(),
            "{name}: configured"
        );
        if !is_command_config_value(config) {
            let resolved = ovo_ai::auth::config_value::resolve_template(
                &parse_config_value_template(config),
                &env,
            );
            assert_eq!(
                resolved,
                expected["resolved"].as_str().map(str::to_owned),
                "{name}: resolved"
            );
        }
    }
}

#[cfg(feature = "runtime")]
#[tokio::test]
async fn runtime_credentials_overlay() {
    use std::future::Future;

    use ovo_ai::auth::store::{CredentialStore, InMemoryCredentialStore, RuntimeCredentials};

    let inner = InMemoryCredentialStore::new();
    let modify =
        |_: Option<Credential>| -> Pin<Box<dyn Future<Output = Option<Credential>> + Send>> {
            Box::pin(async {
                Some(Credential::ApiKey(ApiKeyCredential {
                    key: Some(SecretString::from("stored")),
                    env: None,
                }))
            })
        };
    inner
        .modify("openai", Box::new(modify))
        .await
        .unwrap_or_else(|e| panic!("modify: {e}"));
    let overlay = RuntimeCredentials::new(Box::new(inner));
    overlay.set_runtime_api_key("openai", "runtime").await;
    let runtime_key = |credential: Option<Credential>| match credential {
        Some(Credential::ApiKey(c)) => c.key.map(|k| k.expose_secret().to_owned()),
        _ => panic!("expected api_key"),
    };
    assert_eq!(
        runtime_key(
            overlay
                .read("openai")
                .await
                .unwrap_or_else(|e| panic!("read: {e}"))
        ),
        Some(String::from("runtime"))
    );
    overlay.remove_runtime_api_key("openai").await;
    assert_eq!(
        runtime_key(
            overlay
                .read("openai")
                .await
                .unwrap_or_else(|e| panic!("read: {e}"))
        ),
        Some(String::from("stored"))
    );
}

#[cfg(all(unix, feature = "host"))]
#[tokio::test]
async fn failed_command_debug_keeps_input_private() {
    let cache = ovo_ai::auth::CommandCache::default();
    let runner = ovo_ai::auth::resolve::ProcessCommandRunner::default();
    let marker = format!("OvoInput{}", std::process::id());
    assert!(
        cache
            .run(&runner, &format!("false {marker}"))
            .await
            .is_none()
    );
    assert!(!format!("{cache:?} {cache:#?}").contains(&marker));
}

#[cfg(all(unix, feature = "host"))]
#[tokio::test]
async fn successful_command_debug_keeps_output_private() {
    let cache = ovo_ai::auth::CommandCache::default();
    let runner = ovo_ai::auth::resolve::ProcessCommandRunner::default();
    let marker = format!("OvoOutput{}", std::process::id());
    let command = format!("printf '%s%s' OvoOutput {}", std::process::id());
    assert!(!command.contains(&marker));
    assert_eq!(
        cache.run(&runner, &command).await.as_deref(),
        Some(marker.as_str())
    );
    assert!(!format!("{cache:?} {cache:#?}").contains(&marker));
}

/// C4 — a timed-out `!command` kills its whole process group, not
/// just the shell.
#[cfg(all(unix, feature = "host"))]
#[tokio::test]
async fn command_timeout_kills_the_process_group() {
    use ovo_ai::auth::config_value::CommandRunner;
    use ovo_ai::auth::resolve::ProcessCommandRunner;

    let tmp = std::env::temp_dir().join(format!("ovo-c4-{}", std::process::id()));
    let runner = {
        let mut value = ProcessCommandRunner::default();
        value.timeout_ms = 300;
        value
    };
    let command = format!("sleep 30 & echo $! > {}; wait", tmp.display());
    let start = std::time::Instant::now();
    let result = runner.run(&command).await;
    assert!(result.is_none(), "timeout must return None");
    assert!(start.elapsed() < std::time::Duration::from_secs(2));
    let pid = std::fs::read_to_string(&tmp)
        .unwrap_or_else(|e| panic!("tmpfile: {e}"))
        .trim()
        .to_owned();
    std::fs::remove_file(&tmp).ok();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let status = std::process::Command::new("kill")
        .args(["-0", &pid])
        .status()
        .unwrap_or_else(|e| panic!("kill -0: {e}"));
    assert!(!status.success(), "grandchild {pid} must be dead");
}
