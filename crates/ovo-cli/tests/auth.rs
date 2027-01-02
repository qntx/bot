//! Integration tests for `ovo auth` commands (`CLI-AUTH` and `CLI-LOGIN`).

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    clippy::shadow_unrelated,
    clippy::disallowed_methods,
    reason = "subprocess integration tests"
)]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use common::padded_root;
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

struct Root {
    _temp: tempfile::TempDir,
    root: PathBuf,
}

impl Root {
    fn new() -> Self {
        let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical");
        let temp = tempfile::Builder::new()
            .prefix("ovo-auth-test-")
            .tempdir_in(temp_root)
            .expect("tempdir");
        let root = padded_root(temp.path());
        for dir in ["work", "home", "tmp"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        Self { _temp: temp, root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn agent_dir(&self) -> PathBuf {
        self.root.join("agent")
    }

    fn write_auth(&self, value: &Value) {
        std::fs::create_dir_all(self.agent_dir()).expect("mkdir agent");
        let text = serde_json::to_string_pretty(value).expect("serialize auth.json");
        std::fs::write(self.agent_dir().join("auth.json"), text).expect("write auth.json");
    }

    fn write_models(&self, value: &Value) {
        std::fs::create_dir_all(self.agent_dir()).expect("mkdir agent");
        let text = serde_json::to_string_pretty(value).expect("serialize models.json");
        std::fs::write(self.agent_dir().join("models.json"), text).expect("write models.json");
    }

    fn command(&self, argv: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
        command
            .args(argv)
            .current_dir(self.path().join("work"))
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", self.path().join("home"))
            .env("TMPDIR", self.path().join("tmp"))
            .env("TZ", "UTC")
            .env("OVO_CODING_AGENT_DIR", self.agent_dir())
            .env("OVO_PACKAGE_DIR", "/pi-package")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    fn run(&self, argv: &[&str]) -> Output {
        self.command(argv).output().expect("run ovo")
    }
}

fn stdout_str(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("utf8 stdout")
}

fn stderr_str(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("utf8 stderr")
}

fn exit_code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

fn future_ms(offset_ms: i64) -> i64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("epoch")
        .as_millis();
    i64::try_from(now).expect("epoch ms fits i64") + offset_ms
}

fn radius_models_config(base_url: &str) -> Value {
    json!({
        "providers": {
            "test-radius": {
                "name": "Test Radius",
                "baseUrl": base_url,
                "oauth": "radius",
                "api": "pi-messages",
                "models": [
                    {
                        "id": "rad-1",
                        "name": "Rad 1"
                    }
                ]
            }
        }
    })
}

fn assert_help_and_missing_states() {
    let help_root = Root::new();
    for args in [
        &["auth"][..],
        &["auth", "help"][..],
        &["auth", "--help"][..],
    ] {
        let out = help_root.run(args);
        assert_eq!(exit_code(&out), 0, "help {:?}: {}", args, stderr_str(&out));
        assert!(
            stdout_str(&out).contains("auth check"),
            "help mentions auth check"
        );
        assert!(
            stdout_str(&out).contains("auth print-api-key"),
            "help mentions print-api-key"
        );
        assert!(
            stdout_str(&out).contains("auth print-bearer-token"),
            "help mentions print-bearer-token"
        );
        assert!(!help_root.agent_dir().exists(), "help creates no agent dir");
    }

    let unknown = help_root.run(&["auth", "bogus"]);
    assert_eq!(exit_code(&unknown), 1, "unknown auth command exits 1");
    assert_eq!(
        unknown.stdout,
        Vec::<u8>::new(),
        "unknown auth cmd writes no stdout"
    );
    assert!(
        stderr_str(&unknown).contains("Unknown auth command"),
        "stderr mentions unknown command"
    );

    let missing_root = Root::new();
    let out = missing_root.run(&["auth", "check", "--provider", "anthropic", "--no-refresh"]);
    assert_eq!(exit_code(&out), 1, "missing auth -> not_ready/1");
    assert_eq!(stdout_str(&out), "not_ready\n", "missing auth stdout");
    assert!(!missing_root.agent_dir().exists(), "no dir created");

    let out = missing_root.run(&[
        "auth",
        "check",
        "--provider",
        "anthropic",
        "--no-refresh",
        "--json",
    ]);
    assert_eq!(exit_code(&out), 1, "missing auth json -> exit 1");
    let parsed: Value = serde_json::from_str(stdout_str(&out).trim()).expect("json");
    assert_eq!(
        parsed,
        json!({
            "status": "not_ready",
            "provider": "anthropic",
            "reason": "credentials_not_configured"
        }),
        "missing auth json payload"
    );
    assert!(!missing_root.agent_dir().exists(), "no dir created");

    let out = missing_root.run(&[
        "auth",
        "check",
        "--provider",
        "no-such-provider",
        "--no-refresh",
        "--json",
    ]);
    assert_eq!(exit_code(&out), 1, "unknown provider -> exit 1");
    let parsed: Value = serde_json::from_str(stdout_str(&out).trim()).expect("json");
    assert_eq!(
        parsed,
        json!({
            "status": "not_ready",
            "provider": "no-such-provider",
            "reason": "provider_not_found"
        }),
        "unknown provider json payload"
    );
}

fn assert_invalid_and_readonly_guards() {
    let oversized_root = Root::new();
    std::fs::create_dir_all(oversized_root.agent_dir()).expect("mkdir");
    let oversize_bytes = vec![b' '; 4 * 1024 * 1024 + 1];
    std::fs::write(
        oversized_root.agent_dir().join("auth.json"),
        &oversize_bytes,
    )
    .expect("write oversize");
    let out = oversized_root.run(&[
        "auth",
        "check",
        "--provider",
        "anthropic",
        "--no-refresh",
        "--json",
    ]);
    assert_eq!(exit_code(&out), 2, "oversize auth.json -> invalid/2");
    let parsed: Value = serde_json::from_str(stdout_str(&out).trim()).expect("json");
    assert_eq!(parsed["status"], "invalid", "oversize status");
    assert_eq!(parsed["reason"], "invalid_state", "oversize reason");
    assert!(
        !oversized_root.agent_dir().join("auth.json.lock").exists(),
        "no lock created"
    );

    for (label, bytes) in [
        ("invalid-utf8", b"{\xff}".to_vec()),
        ("malformed-json", b"{not json".to_vec()),
        (
            "invalid-entry",
            br#"{"anthropic":{"type":"oauth","access":"a"}}"#.to_vec(),
        ),
    ] {
        let bad_root = Root::new();
        std::fs::create_dir_all(bad_root.agent_dir()).expect("mkdir");
        let auth_path = bad_root.agent_dir().join("auth.json");
        std::fs::write(&auth_path, &bytes).expect("write bad");
        let out = bad_root.run(&["auth", "check", "--provider", "anthropic", "--no-refresh"]);
        assert_eq!(exit_code(&out), 2, "{label} -> invalid/2");
        assert_eq!(stdout_str(&out), "invalid\n", "{label} stdout");
        assert_eq!(
            std::fs::read(&auth_path).expect("read"),
            bytes,
            "{label} unchanged"
        );
        assert!(
            !bad_root.agent_dir().join("auth.json.lock").exists(),
            "{label} created no lock"
        );
    }

    let cmd_root = Root::new();
    let marker_file = cmd_root.path().join("command-ran");
    let cmd_value = format!("!touch '{}' && echo synthetic-key", marker_file.display());
    cmd_root.write_auth(&json!({
        "anthropic": { "type": "api_key", "key": cmd_value }
    }));
    let out = cmd_root.run(&["auth", "check", "--provider", "anthropic", "--no-refresh"]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert_eq!(stdout_str(&out), "ready\n", "command auth ready");
    assert!(
        !marker_file.exists(),
        "read-only check must not run !command"
    );
}

fn assert_readonly_templates_and_oauth() {
    let tpl_root = Root::new();
    tpl_root.write_auth(&json!({
        "anthropic": {
            "type": "api_key",
            "key": "$SYNTH_TPL_KEY",
            "env": { "SYNTH_TPL_KEY": "synth-tpl-value" }
        }
    }));
    let out = tpl_root.run(&[
        "auth",
        "check",
        "--provider",
        "anthropic",
        "--no-refresh",
        "--credentials",
        "--json",
    ]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    let parsed: Value = serde_json::from_str(stdout_str(&out).trim()).expect("json");
    assert_eq!(
        parsed,
        json!({
            "status": "ready",
            "provider": "anthropic",
            "authType": "api_key",
            "credentials": "synth-tpl-value"
        }),
        "template check json"
    );
    let plain = tpl_root.run(&[
        "auth",
        "check",
        "--provider",
        "anthropic",
        "--no-refresh",
        "--credentials",
    ]);
    assert_eq!(exit_code(&plain), 0, "plain check exit 0");
    assert_eq!(
        stdout_str(&plain),
        "synth-tpl-value\n",
        "plain check output"
    );

    let model_out = tpl_root.run(&[
        "auth",
        "check",
        "--model",
        "anthropic/claude-opus-5-5",
        "--no-refresh",
    ]);
    assert_eq!(
        exit_code(&model_out),
        0,
        "stderr: {}",
        stderr_str(&model_out)
    );
    assert_eq!(stdout_str(&model_out), "ready\n", "model check output");

    let oauth_ro_root = Root::new();
    oauth_ro_root.write_auth(&json!({
        "openai-codex": {
            "type": "oauth",
            "access": "synth-ro-access",
            "refresh": "synth-ro-refresh",
            "expires": future_ms(-60_000)
        }
    }));
    let out = oauth_ro_root.run(&[
        "auth",
        "check",
        "--provider",
        "openai-codex",
        "--no-refresh",
        "--credentials",
        "--json",
    ]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    let parsed: Value = serde_json::from_str(stdout_str(&out).trim()).expect("json");
    assert_eq!(parsed["status"], "ready", "oauth ro status");
    assert_eq!(parsed["authType"], "oauth", "oauth ro type");
    assert_eq!(parsed["credentials"], "synth-ro-access", "oauth ro access");
}

async fn assert_oauth_refresh_and_failures() {
    let server = MockServer::start().await;
    let rotated_access = "synth-refreshed-access-token";
    let rotated_refresh = "synth-refreshed-refresh-token";
    let new_expires = future_ms(3_600_000);
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": rotated_access,
            "refresh_token": rotated_refresh,
            "expires_in": 3600
        })))
        .expect(1)
        .mount(&server)
        .await;

    let refresh_root = Root::new();
    refresh_root.write_models(&radius_models_config(&format!("{}/v1", server.uri())));
    refresh_root.write_auth(&json!({
        "test-radius": {
            "type": "oauth",
            "access": "synth-old-access",
            "refresh": "synth-old-refresh",
            "expires": future_ms(60_000)
        }
    }));
    let out = refresh_root.run(&[
        "auth",
        "print-bearer-token",
        "--provider",
        "test-radius",
        "--min-expiry",
        "30m",
    ]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert_eq!(
        stdout_str(&out),
        format!("{rotated_access}\n"),
        "prints rotated access token"
    );
    let persisted: Value = serde_json::from_str(
        &std::fs::read_to_string(refresh_root.agent_dir().join("auth.json")).expect("read auth"),
    )
    .expect("parse auth");
    assert_eq!(
        persisted["test-radius"]["access"], rotated_access,
        "persisted access"
    );
    assert_eq!(
        persisted["test-radius"]["refresh"], rotated_refresh,
        "persisted refresh"
    );
    assert!(
        persisted["test-radius"]["expires"].as_i64().unwrap_or(0) > future_ms(1_800_000),
        "persisted expires updated (around {new_expires})"
    );
}

async fn assert_oauth_check_and_failure_redaction() {
    let check_refresh_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "synth-check-fresh",
            "refresh_token": "synth-check-refresh",
            "expires_in": 3600
        })))
        .expect(1)
        .mount(&check_refresh_server)
        .await;
    let check_refresh_root = Root::new();
    check_refresh_root.write_models(&radius_models_config(&format!(
        "{}/v1",
        check_refresh_server.uri()
    )));
    check_refresh_root.write_auth(&json!({
        "test-radius": {
            "type": "oauth",
            "access": "synth-expired-access",
            "refresh": "synth-expired-refresh",
            "expires": future_ms(-10_000)
        }
    }));
    let out = check_refresh_root.run(&[
        "auth",
        "check",
        "--provider",
        "test-radius",
        "--credentials",
    ]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert_eq!(
        stdout_str(&out),
        "synth-check-fresh\n",
        "check refreshes expired oauth"
    );

    let fail_server = MockServer::start().await;
    let fail_secret = "synth-fail-secret-value";
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": "invalid_grant",
            "error_description": format!("bad token {fail_secret}")
        })))
        .mount(&fail_server)
        .await;
    let fail_root = Root::new();
    fail_root.write_models(&radius_models_config(&format!("{}/v1", fail_server.uri())));
    fail_root.write_auth(&json!({
        "test-radius": {
            "type": "oauth",
            "access": fail_secret,
            "refresh": "synth-fail-refresh",
            "expires": future_ms(60_000)
        }
    }));
    let out = fail_root.run(&[
        "auth",
        "print-bearer-token",
        "--provider",
        "test-radius",
        "--min-expiry",
        "30m",
    ]);
    assert_eq!(exit_code(&out), 1, "failed refresh exits 1");
    assert_eq!(
        out.stdout,
        Vec::<u8>::new(),
        "failed bearer print emits no stdout"
    );
    assert!(
        !stderr_str(&out).contains(fail_secret),
        "stderr must not echo token"
    );
    assert!(
        !stderr_str(&out).contains("synth-fail-refresh"),
        "stderr must not echo refresh token"
    );
}

fn assert_print_and_flag_validation() {
    let api_root = Root::new();
    api_root.write_auth(&json!({
        "anthropic": { "type": "api_key", "key": "synth-anthropic-key" },
        "openai-codex": {
            "type": "oauth",
            "access": "synth-oauth-only-access",
            "refresh": "synth-oauth-only-refresh",
            "expires": future_ms(3_600_000)
        }
    }));
    let out = api_root.run(&["auth", "print-api-key", "--provider", "anthropic"]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert_eq!(stdout_str(&out), "synth-anthropic-key\n", "prints api key");

    let out = api_root.run(&["auth", "print-api-key", "--provider", "openai-codex"]);
    assert_eq!(exit_code(&out), 1, "oauth rejected for print-api-key");
    assert_eq!(out.stdout, Vec::<u8>::new(), "no stdout on oauth mismatch");
    assert!(
        stderr_str(&out).contains("OAuth"),
        "stderr explains oauth mismatch"
    );
    assert!(
        !stderr_str(&out).contains("synth-oauth-only-access"),
        "no secret echo"
    );

    let out = api_root.run(&["auth", "print-bearer-token", "--provider", "anthropic"]);
    assert_eq!(
        exit_code(&out),
        1,
        "api key rejected for print-bearer-token"
    );
    assert_eq!(out.stdout, Vec::<u8>::new(), "no stdout on key mismatch");
    assert!(
        !stderr_str(&out).contains("synth-anthropic-key"),
        "no secret echo"
    );
}

fn assert_ambiguity_and_flag_validation() {
    let api_root = Root::new();
    let ambig_root = Root::new();
    ambig_root.write_models(&json!({
        "providers": {
            "prov-a": {
                "baseUrl": "https://a.invalid/v1",
                "apiKey": "synth-secret-a",
                "api": "openai-completions",
                "models": [{ "id": "shared-model" }]
            },
            "prov-b": {
                "baseUrl": "https://b.invalid/v1",
                "apiKey": "synth-secret-b",
                "api": "openai-completions",
                "models": [{ "id": "shared-model" }]
            }
        }
    }));
    let out = ambig_root.run(&["auth", "print-api-key", "--model", "shared-model"]);
    assert_eq!(exit_code(&out), 1, "ambiguous model exits 1");
    assert_eq!(
        out.stdout,
        Vec::<u8>::new(),
        "ambiguous match writes no stdout"
    );
    let err = stderr_str(&out);
    assert!(
        err.contains("Multiple configured providers matched"),
        "err: {err}"
    );
    assert!(
        !err.contains("synth-secret-a") && !err.contains("synth-secret-b"),
        "no secret echo on ambiguity"
    );

    for args in [
        &["auth", "print-api-key", "--provider", "anthropic", "--json"][..],
        &[
            "auth",
            "check",
            "--provider",
            "anthropic",
            "--min-expiry",
            "30m",
        ][..],
        &[
            "auth",
            "print-bearer-token",
            "--provider",
            "test-radius",
            "--min-expiry",
            "30d",
        ][..],
        &[
            "auth",
            "print-bearer-token",
            "--provider",
            "test-radius",
            "--min-expiry",
            "abc",
        ][..],
        &[
            "auth",
            "print-bearer-token",
            "--provider",
            "test-radius",
            "--min-expiry",
            "99999999999999999999h",
        ][..],
        &[
            "auth",
            "check",
            "--provider",
            "anthropic",
            "--api-key=synth-inline-secret",
        ][..],
    ] {
        let out = api_root.run(args);
        assert_eq!(exit_code(&out), 1, "expected exit 1 for {args:?}");
        assert_eq!(
            out.stdout,
            Vec::<u8>::new(),
            "expected no stdout for {args:?}"
        );
        assert!(
            !stderr_str(&out).contains("synth-inline-secret"),
            "stderr must not echo inline secret"
        );
    }
}

/// parity: CLI-AUTH
#[tokio::test(flavor = "multi_thread")]
async fn auth_check_and_print() {
    assert_help_and_missing_states();
    assert_invalid_and_readonly_guards();
    assert_readonly_templates_and_oauth();
    assert_oauth_refresh_and_failures().await;
    assert_oauth_check_and_failure_redaction().await;
    assert_print_and_flag_validation();
    assert_ambiguity_and_flag_validation();
}
