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

async fn assert_print_restores_remote_catalog() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    let root = Root::new();
    std::fs::create_dir_all(root.agent_dir()).expect("mkdir agent");
    std::fs::write(
        root.agent_dir().join("models-store.json"),
        json!({
            "anthropic": {
                "checkedAt": 2_000_000_000_000_i64,
                "lastModified": 2_000_000_000_000_i64,
                "models": [{
                    "id": "claude-remote-only-test",
                    "name": "Claude Remote Only",
                    "api": "anthropic-messages",
                    "provider": "anthropic",
                    "baseUrl": "https://api.anthropic.com",
                    "reasoning": false,
                    "input": ["text"],
                    "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
                    "contextWindow": 200_000,
                    "maxTokens": 16_384
                }]
            },
            "openai-codex": {
                "checkedAt": 2_000_000_000_000_i64,
                "lastModified": 2_000_000_000_000_i64,
                "models": [{
                    "id": "codex-remote-only-test",
                    "name": "Codex Remote Only",
                    "api": "openai-codex-responses",
                    "provider": "openai-codex",
                    "baseUrl": "https://chatgpt.com/backend-api",
                    "reasoning": false,
                    "input": ["text"],
                    "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
                    "contextWindow": 200_000,
                    "maxTokens": 16_384
                }]
            }
        })
        .to_string(),
    )
    .expect("seed models-store.json");
    root.write_auth(&json!({
        "anthropic": { "type": "api_key", "key": "synth-stored-anthropic-remote" },
        "openai-codex": {
            "type": "oauth",
            "access": "synth-stored-codex-remote",
            "refresh": "synth-stored-codex-refresh",
            "expires": future_ms(3_600_000)
        }
    }));

    let api_out = root
        .command(&[
            "auth",
            "print-api-key",
            "--model",
            "anthropic/claude-remote-only-test",
        ])
        .env("OVO_TEST_CATALOG_BASE_URL", server.uri())
        .output()
        .expect("print-api-key remote model");
    assert_eq!(
        exit_code(&api_out),
        0,
        "print-api-key must restore models-store.json; stderr: {}",
        stderr_str(&api_out)
    );
    assert_eq!(
        stdout_str(&api_out),
        "synth-stored-anthropic-remote\n",
        "print-api-key outputs stored Anthropic secret"
    );

    let oauth_out = root
        .command(&[
            "auth",
            "print-bearer-token",
            "--model",
            "openai-codex/codex-remote-only-test",
        ])
        .env("OVO_TEST_CATALOG_BASE_URL", server.uri())
        .output()
        .expect("print-bearer-token remote model");
    assert_eq!(
        exit_code(&oauth_out),
        0,
        "print-bearer-token must restore models-store.json; stderr: {}",
        stderr_str(&oauth_out)
    );
    assert_eq!(
        stdout_str(&oauth_out),
        "synth-stored-codex-remote\n",
        "print-bearer-token outputs stored Codex token"
    );

    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        0,
        "print commands must perform zero catalog HTTP requests"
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
    // 1. Seed models-store.json with newer remote-only models for both API-key and OAuth print.
    assert_print_restores_remote_catalog().await;
    assert_print_and_flag_validation();
    assert_ambiguity_and_flag_validation();
}

#[cfg(unix)]
struct PtySession {
    controller: std::fs::File,
    slave_read: std::fs::File,
    child: std::process::Child,
    stderr_handle: std::thread::JoinHandle<String>,
}

#[cfg(unix)]
impl PtySession {
    fn open_pair() -> (std::fs::File, std::fs::File) {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};

        let controller_fd = openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).expect("openpt");
        grantpt(&controller_fd).expect("grantpt");
        unlockpt(&controller_fd).expect("unlockpt");
        let slave_name = ptsname(&controller_fd, Vec::new()).expect("ptsname");
        let slave_path = Path::new(OsStr::from_bytes(slave_name.as_bytes()));
        let slave = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(slave_path)
            .expect("open pty slave");
        (std::fs::File::from(controller_fd), slave)
    }

    fn spawn(root: &Root, argv: &[&str], extra_env: &[(&str, &str)]) -> Self {
        use std::io::Read as _;

        let (controller, slave_in) = Self::open_pair();
        let slave_out = slave_in.try_clone().expect("clone pty slave");
        let slave_read = slave_in.try_clone().expect("clone pty reader");

        let mut command = root.command(argv);
        for (key, value) in extra_env {
            command.env(key, value);
        }
        command
            .stdin(Stdio::from(slave_in))
            .stdout(Stdio::from(slave_out))
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn with pty");
        let mut stderr = child.stderr.take().expect("stderr");
        let stderr_handle = std::thread::spawn(move || {
            let mut text = String::new();
            drop(stderr.read_to_string(&mut text));
            text
        });
        Self {
            controller,
            slave_read,
            child,
            stderr_handle,
        }
    }

    fn spawn_half_tty(root: &Root, argv: &[&str], stdin_tty: bool, stdout_tty: bool) -> Output {
        let (_controller, slave) = Self::open_pair();
        let mut command = root.command(argv);
        if stdin_tty {
            command.stdin(Stdio::from(slave.try_clone().expect("clone stdin pty")));
        } else {
            command.stdin(Stdio::null());
        }
        if stdout_tty {
            command.stdout(Stdio::from(slave));
        } else {
            command.stdout(Stdio::piped());
        }
        command.stderr(Stdio::piped());
        command.output().expect("run half-tty command")
    }

    fn termios(&self) -> rustix::termios::Termios {
        rustix::termios::tcgetattr(&self.slave_read).expect("tcgetattr")
    }

    fn send_sigint(&self) {
        let pid = rustix::process::Pid::from_child(&self.child);
        rustix::process::kill_process(pid, rustix::process::Signal::INT).expect("send SIGINT");
    }

    fn write_all(&mut self, bytes: &[u8]) {
        use std::io::Write as _;
        self.controller.write_all(bytes).expect("write pty");
        self.controller.flush().expect("flush pty");
    }

    fn read_until(&mut self, needle: &str) -> String {
        use std::io::Read as _;

        use rustix::event::{PollFd, PollFlags, Timespec, poll};

        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            let mut fds = [PollFd::new(&self.controller, PollFlags::IN)];
            let timeout = Timespec {
                tv_sec: 0,
                tv_nsec: 50_000_000,
            };
            if poll(&mut fds, Some(&timeout)).unwrap_or(0) == 0 {
                continue;
            }
            let read = match self.controller.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) if error.raw_os_error() == Some(5) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    assert_eq!(error.kind(), std::io::ErrorKind::Other, "read pty: {error}");
                    break;
                }
            };
            out.extend_from_slice(&buf[..read]);
            let text = String::from_utf8_lossy(&out);
            if text.contains(needle) {
                return text.into_owned();
            }
        }
        assert!(
            String::from_utf8_lossy(&out).contains(needle),
            "timed out waiting for {needle:?}; got {:?}",
            String::from_utf8_lossy(&out)
        );
        String::from_utf8_lossy(&out).into_owned()
    }

    fn finish(self, initial_output: String) -> (String, String, i32, rustix::termios::Termios) {
        let mut child = self.child;
        let controller = self.controller;
        let slave_read = self.slave_read;
        let stderr_handle = self.stderr_handle;
        let reader = std::thread::spawn(move || drain_pty_controller(controller, initial_output));
        let status = child.wait().expect("wait child");
        let after_termios = rustix::termios::tcgetattr(&slave_read).expect("tcgetattr after");
        // Drop the last slave fd so the controller reader sees EOF/EIO and exits.
        drop(slave_read);
        let stdout = reader.join().expect("join stdout");
        let stderr = stderr_handle.join().expect("join stderr");
        (stdout, stderr, status.code().unwrap_or(-1), after_termios)
    }
}

#[cfg(unix)]
fn drain_pty_controller(mut controller: std::fs::File, initial_output: String) -> String {
    use std::io::Read as _;

    let mut out = initial_output.into_bytes();
    let mut buf = [0u8; 4096];
    loop {
        match controller.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(error) if error.raw_os_error() == Some(5) => break,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                assert!(
                    error.raw_os_error() == Some(5),
                    "read pty controller: {error}"
                );
                break;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(unix)]
fn assert_termios_restored(
    before: &rustix::termios::Termios,
    after: &rustix::termios::Termios,
    label: &str,
) {
    use rustix::termios::LocalModes;
    // macOS/BSD kernels may leave the transient PENDIN flag set when restoring
    // canonical mode after raw input.
    assert_eq!(
        after.local_modes.difference(LocalModes::PENDIN),
        before.local_modes.difference(LocalModes::PENDIN),
        "{label}: local_modes must be restored"
    );
    assert_eq!(
        after.input_modes, before.input_modes,
        "{label}: input_modes must be restored"
    );
}

fn assert_login_non_tty_and_usage() {
    let root = Root::new();
    let out = root.run(&["auth", "login", "anthropic", "--api-key"]);
    assert_eq!(exit_code(&out), 1, "non-TTY login exits 1");
    assert_eq!(
        out.stdout,
        Vec::<u8>::new(),
        "non-TTY login writes no stdout"
    );
    assert!(
        stderr_str(&out).contains("requires an interactive terminal"),
        "stderr: {}",
        stderr_str(&out)
    );
    assert!(!root.agent_dir().exists(), "non-TTY login creates no files");

    #[cfg(unix)]
    for (stdin_tty, stdout_tty, label) in [
        (true, false, "stdin-tty-only"),
        (false, true, "stdout-tty-only"),
    ] {
        let half_root = Root::new();
        let half = PtySession::spawn_half_tty(
            &half_root,
            &["auth", "login", "anthropic", "--api-key"],
            stdin_tty,
            stdout_tty,
        );
        assert_eq!(exit_code(&half), 1, "{label} exits 1");
        assert!(
            stderr_str(&half).contains("requires an interactive terminal"),
            "{label} stderr: {}",
            stderr_str(&half)
        );
        assert!(!half_root.agent_dir().exists(), "{label} creates no files");
    }

    for args in [
        &["auth", "login"][..],
        &["auth", "login", "anthropic", "--api-key", "--no-browser"][..],
        &["auth", "login", "bad\x1b[31mprov"][..],
        &["auth", "login", "openai-codex", "--api-key"][..],
    ] {
        let out = root.run(args);
        assert_eq!(exit_code(&out), 1, "expected exit 1 for {args:?}");
        assert_eq!(out.stdout, Vec::<u8>::new(), "no stdout for {args:?}");
        assert!(
            !stderr_str(&out).contains('\x1b'),
            "control characters sanitized for {args:?}"
        );
        assert!(!root.agent_dir().exists(), "no files created for {args:?}");
    }
}

#[cfg(unix)]
fn assert_pty_api_key_happy_and_limits() {
    let root = Root::new();
    let secret = "synth-hidden-api-key-12345";
    let mut pty = PtySession::spawn(
        &root,
        &["auth", "login", "anthropic", "--api-key"],
        &[("OVO_OFFLINE", "1")],
    );
    let before = pty.termios();
    let prompt = pty.read_until("Enter Anthropic API key");
    pty.write_all(format!("{secret}\r").as_bytes());
    let (stdout, stderr, code, after) = pty.finish(prompt);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        !stdout.contains(secret),
        "secret must not echo to pty stdout"
    );
    assert!(!stderr.contains(secret), "secret must not echo to stderr");
    assert_termios_restored(&before, &after, "happy-path");
    let auth_path = root.agent_dir().join("auth.json");
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(&auth_path).expect("read auth"))
            .expect("parse auth");
    assert_eq!(saved["anthropic"]["type"], "api_key", "saved type");
    assert_eq!(saved["anthropic"]["key"], secret, "saved key");
    assert!(
        !root.agent_dir().join("settings.json").exists(),
        "anthropic login does not write deviceId"
    );
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&auth_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "auth.json created with mode 0600");
    }

    let exact_root = Root::new();
    let exact_secret = "e".repeat(16 * 1024);
    let mut pty = PtySession::spawn(
        &exact_root,
        &["auth", "login", "anthropic", "--api-key"],
        &[("OVO_OFFLINE", "1")],
    );
    let before_exact = pty.termios();
    let prompt_exact = pty.read_until("Enter Anthropic API key");
    pty.write_all(format!("{exact_secret}\r").as_bytes());
    let (stdout, stderr, code, after_exact) = pty.finish(prompt_exact);
    assert_eq!(code, 0, "exact 16 KiB secret accepted; stderr: {stderr}");
    assert!(!stdout.contains(&exact_secret), "no echo on stdout");
    assert!(!stderr.contains(&exact_secret), "no echo on stderr");
    assert_termios_restored(&before_exact, &after_exact, "exact-16k");

    let over_root = Root::new();
    let over_secret = "k".repeat(16 * 1024 + 1);
    let mut pty = PtySession::spawn(
        &over_root,
        &["auth", "login", "anthropic", "--api-key"],
        &[("OVO_OFFLINE", "1")],
    );
    let before_over = pty.termios();
    let prompt_over = pty.read_until("Enter Anthropic API key");
    pty.write_all(format!("{over_secret}\r").as_bytes());
    let (stdout, stderr, code, after_over) = pty.finish(prompt_over);
    assert_eq!(code, 1, "oversize secret rejected");
    assert!(!stdout.contains(&over_secret), "no echo on stdout");
    assert!(!stderr.contains(&over_secret), "no echo on stderr");
    assert_termios_restored(&before_over, &after_over, "over-16k");
    assert!(
        !over_root.agent_dir().join("auth.json").exists(),
        "oversize secret writes no auth.json"
    );
}

#[cfg(unix)]
fn assert_pty_api_key_cancellations() {
    let cancel_root = Root::new();
    let mut pty = PtySession::spawn(
        &cancel_root,
        &["auth", "login", "anthropic", "--api-key"],
        &[],
    );
    let before_cancel = pty.termios();
    let prompt_cancel = pty.read_until("Enter Anthropic API key");
    pty.write_all(&[0x03]);
    let (_, stderr, code, after_cancel) = pty.finish(prompt_cancel);
    assert_eq!(code, 1, "cancelled login exits 1");
    assert!(
        stderr.contains("Login cancelled."),
        "cancelled stderr: {stderr}"
    );
    assert_termios_restored(&before_cancel, &after_cancel, "ctrl-c");
    assert!(
        !cancel_root.agent_dir().join("auth.json").exists(),
        "cancelled login writes no auth.json"
    );

    let sigint_root = Root::new();
    let mut pty = PtySession::spawn(
        &sigint_root,
        &["auth", "login", "anthropic", "--api-key"],
        &[],
    );
    let before_sigint = pty.termios();
    let prompt_sigint = pty.read_until("Enter Anthropic API key");
    pty.send_sigint();
    let (_, stderr, code, after_sigint) = pty.finish(prompt_sigint);
    assert_eq!(code, 1, "SIGINT login exits 1");
    assert!(
        stderr.contains("Login cancelled."),
        "SIGINT stderr: {stderr}"
    );
    assert_termios_restored(&before_sigint, &after_sigint, "sigint");
    assert!(
        !sigint_root.agent_dir().join("auth.json").exists(),
        "SIGINT login writes no auth.json"
    );
}

#[cfg(unix)]
fn assert_pty_api_key_flows() {
    assert_pty_api_key_happy_and_limits();
    assert_pty_api_key_cancellations();
}

#[cfg(unix)]
async fn assert_pty_oauth_and_refresh_cancel() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/device"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "synth-device-code",
            "user_code": "ABCD-1234",
            "verification_uri": format!("{}/verify", server.uri()),
            "interval": 1,
            "expires_in": 60
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/oauth"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "authorizationEndpoint": format!("{}/authorize", server.uri())
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "synth-login-access",
            "refresh_token": "synth-login-refresh",
            "expires_in": 3600
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/config"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_secs(5))
                .set_body_json(json!({
                    "models": []
                })),
        )
        .mount(&server)
        .await;

    // 1. With --no-browser, no browser launch occurs; SIGINT during post-commit refresh keeps login.
    let root = Root::new();
    let browser_log = root.agent_dir().join("browser.log");
    root.write_models(&radius_models_config(&format!("{}/v1", server.uri())));
    let mut pty = PtySession::spawn(
        &root,
        &["auth", "login", "test-radius", "--no-browser"],
        &[(
            "OVO_TEST_BROWSER_LOG",
            browser_log.to_str().expect("utf8 path"),
        )],
    );
    let initial = pty.read_until("Credentials saved to");
    pty.send_sigint();
    let (stdout, stderr, code, _) = pty.finish(initial);
    assert_eq!(code, 0, "refresh cancel keeps exit 0; stderr: {stderr}");
    assert!(
        stdout.contains("Skipped the Test Radius model catalog refresh"),
        "expected skipped notice; stdout: {stdout}"
    );
    assert!(
        !browser_log.exists(),
        "--no-browser must not invoke browser launcher"
    );
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(root.agent_dir().join("auth.json")).expect("read auth"),
    )
    .expect("parse auth");
    assert_eq!(
        saved["test-radius"]["access"], "synth-login-access",
        "credential preserved after refresh cancel"
    );

    // 2. Without --no-browser, normalized authorization URL is passed to the browser launcher.
    let browser_root = Root::new();
    let browser_log_open = browser_root.agent_dir().join("browser.log");
    browser_root.write_models(&radius_models_config(&format!("{}/v1", server.uri())));
    let mut pty = PtySession::spawn(
        &browser_root,
        &["auth", "login", "test-radius"],
        &[(
            "OVO_TEST_BROWSER_LOG",
            browser_log_open.to_str().expect("utf8 path"),
        )],
    );
    let initial = pty.read_until("To use \"");
    pty.send_sigint();
    let (_, stderr, code, _) = pty.finish(initial);
    assert_eq!(code, 1, "cancelled browser login exits 1; stderr: {stderr}");
    let logged = std::fs::read_to_string(&browser_log_open).expect("browser log written");
    assert!(
        logged
            .trim()
            .starts_with(&format!("{}/authorize?", server.uri())),
        "normalized authorization URL passed to browser launcher: {logged}"
    );
}

fn assert_auth_logout() {
    let empty_root = Root::new();
    let out = empty_root.run(&["auth", "logout", "anthropic"]);
    assert_eq!(exit_code(&out), 0, "logout absent exits 0");
    assert!(
        stdout_str(&out).contains("No stored credentials for Anthropic"),
        "stdout: {}",
        stdout_str(&out)
    );
    assert!(!empty_root.agent_dir().exists(), "logout creates no files");

    let root = Root::new();
    root.write_auth(&json!({
        "anthropic": { "type": "api_key", "key": "synth-keep-or-del" },
        "openai-codex": {
            "type": "oauth",
            "access": "synth-codex-access",
            "refresh": "synth-codex-refresh",
            "expires": future_ms(3_600_000)
        },
        "custom-ext": { "type": "api_key", "key": "synth-ext-key" }
    }));

    let out = root.run(&["auth", "logout", "anthropic"]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert!(
        stdout_str(&out).contains("Removed stored API key for Anthropic"),
        "stdout: {}",
        stdout_str(&out)
    );

    let out = root.run(&["auth", "logout", "openai-codex"]);
    assert_eq!(exit_code(&out), 0, "stderr: {}", stderr_str(&out));
    assert!(
        stdout_str(&out).contains("Logged out of OpenAI Codex"),
        "stdout: {}",
        stdout_str(&out)
    );

    let out = root.run(&["auth", "logout", "custom-ext"]);
    assert_eq!(exit_code(&out), 0, "extension provider logout by id");

    let remaining: Value = serde_json::from_str(
        &std::fs::read_to_string(root.agent_dir().join("auth.json")).expect("read auth"),
    )
    .expect("parse auth");
    assert_eq!(remaining, json!({}), "all three removed cleanly");

    let bad = root.run(&["auth", "logout", "unknown\x1b[31mprov"]);
    assert_eq!(exit_code(&bad), 1, "unknown logout exits 1");
    assert!(!stderr_str(&bad).contains('\x1b'), "control chars stripped");
}

fn assert_custom_provider_listing_and_oauth_only() {
    let custom_root = Root::new();
    custom_root.write_models(&json!({
        "providers": {
            "my-gateway": {
                "baseUrl": "https://gw.example.com/v1",
                "api": "openai-completions",
                "models": [{ "id": "m1" }]
            }
        }
    }));
    let out = custom_root.run(&["auth", "login", "unknown-provider"]);
    assert_eq!(exit_code(&out), 1, "unknown provider exits 1");
    let err = stderr_str(&out);
    assert!(
        err.contains("Providers:") && err.contains("my-gateway"),
        "custom models.json provider must appear in Providers list; stderr: {err}"
    );
}

#[cfg(unix)]
fn assert_pty_custom_provider_login() {
    let root = Root::new();
    root.write_models(&json!({
        "providers": {
            "my-gateway": {
                "baseUrl": "https://gw.example.com/v1",
                "api": "openai-completions",
                "models": [{ "id": "m1" }]
            }
        }
    }));
    let secret = "synth-custom-gw-key-98765";
    let mut pty = PtySession::spawn(
        &root,
        &["auth", "login", "my-gateway"],
        &[("OVO_OFFLINE", "1")],
    );
    let before = pty.termios();
    let prompt = pty.read_until("Enter API key");
    pty.write_all(format!("{secret}\r").as_bytes());
    let (stdout, stderr, code, after) = pty.finish(prompt);
    assert_eq!(code, 0, "custom provider login failed; stderr: {stderr}");
    assert!(!stdout.contains(secret), "custom secret echoed to stdout");
    assert!(!stderr.contains(secret), "custom secret echoed to stderr");
    assert_termios_restored(&before, &after, "custom-provider");
    let auth_path = root.agent_dir().join("auth.json");
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(&auth_path).expect("read auth"))
            .expect("parse auth");
    assert_eq!(
        saved["my-gateway"]["type"], "api_key",
        "custom provider credential type saved"
    );
    assert_eq!(
        saved["my-gateway"]["key"], secret,
        "custom provider API key saved"
    );
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&auth_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "auth.json created with mode 0600");
    }

    let oauth_root = Root::new();
    oauth_root.write_models(&json!({
        "providers": {
            "openai-codex": {
                "baseUrl": "https://codex.example.invalid/backend-api"
            }
        }
    }));
    let pty = PtySession::spawn(
        &oauth_root,
        &["auth", "login", "openai-codex", "--api-key"],
        &[],
    );
    let (_, stderr, code, _) = pty.finish(String::new());
    assert_eq!(code, 1, "oauth-only provider rejects --api-key");
    assert!(
        stderr.contains("has no API key login. Omit --api-key to sign in."),
        "oauth-only error mismatch; stderr: {stderr}"
    );
}

#[cfg(unix)]
async fn assert_pty_login_offline_and_catalog_url() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/models/providers/anthropic"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Fri, 01 Jan 2027 00:00:00 GMT")
                .set_body_json(json!([])),
        )
        .mount(&server)
        .await;
    let uri = server.uri();

    for (extra_args, extra_env, label) in [
        (&["--offline"][..], vec![], "flag-offline"),
        (&[][..], vec![("PI_OFFLINE", "")], "pi-offline-empty"),
        (&[][..], vec![("PI_OFFLINE", "1")], "pi-offline-1"),
        (&[][..], vec![("OVO_OFFLINE", "1")], "ovo-offline-1"),
    ] {
        let root = Root::new();
        let mut argv = vec!["auth", "login", "anthropic", "--api-key"];
        argv.extend_from_slice(extra_args);
        let mut env = vec![("OVO_TEST_CATALOG_BASE_URL", uri.as_str())];
        env.extend(extra_env);
        let mut pty = PtySession::spawn(&root, &argv, &env);
        let prompt = pty.read_until("Enter Anthropic API key");
        pty.write_all(b"synth-offline-login-key\r");
        let (stdout, stderr, code, _) = pty.finish(prompt);
        assert_eq!(code, 0, "{label} failed; stderr: {stderr}");
        assert!(
            !stdout.contains("could not be refreshed"),
            "{label} printed refresh warning; stdout: {stdout}"
        );
    }
    assert_eq!(
        server.received_requests().await.unwrap_or_default().len(),
        0,
        "offline post-login refresh must perform zero catalog GETs"
    );

    let online_root = Root::new();
    let mut pty = PtySession::spawn(
        &online_root,
        &["auth", "login", "anthropic", "--api-key"],
        &[("OVO_TEST_CATALOG_BASE_URL", uri.as_str())],
    );
    let prompt = pty.read_until("Enter Anthropic API key");
    pty.write_all(b"synth-online-login-key\r");
    let (_, stderr, code, _) = pty.finish(prompt);
    assert_eq!(code, 0, "online login failed; stderr: {stderr}");
    assert!(
        !server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty(),
        "online post-login refresh must hit OVO_TEST_CATALOG_BASE_URL"
    );
}

/// parity: CLI-LOGIN
#[tokio::test(flavor = "multi_thread")]
async fn auth_login_logout() {
    assert_login_non_tty_and_usage();
    assert_custom_provider_listing_and_oauth_only();
    #[cfg(unix)]
    {
        assert_pty_api_key_flows();
        assert_pty_custom_provider_login();
        assert_pty_login_offline_and_catalog_url().await;
        assert_pty_oauth_and_refresh_cancel().await;
    }
    assert_auth_logout();
}
