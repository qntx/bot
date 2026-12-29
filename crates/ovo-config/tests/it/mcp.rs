//! MCP configuration integration tests.

use std::fs;
use std::path::Path;

use ovo_config::mcp::{Exposure, McpConfig, McpConfigError, McpProtocol, McpServer, McpTransport};
use ovo_config::{AgentDir, project_config_dir};
use serde_json::{Map, Value, json};

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap_or_else(|| panic!("missing parent")))
        .unwrap_or_else(|error| panic!("mkdir {}: {error}", path.display()));
    fs::write(path, text).unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

fn agent_and_project(root: &Path) -> (AgentDir, std::path::PathBuf) {
    let agent = AgentDir::new(root.join("agent"));
    let cwd = root.join("project");
    fs::create_dir_all(agent.path()).unwrap_or_else(|error| panic!("mkdir agent: {error}"));
    fs::create_dir_all(project_config_dir(&cwd))
        .unwrap_or_else(|error| panic!("mkdir project config: {error}"));
    (agent, cwd)
}

fn patch(entries: &[(&str, Value)]) -> Map<String, Value> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect()
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn retrying_locks<T>(
    operation: impl Fn() -> Result<T, McpConfigError>,
) -> Result<T, McpConfigError> {
    for attempt in 0..20 {
        match operation() {
            Err(error @ McpConfigError::Lock { .. }) if attempt != 19 => {
                drop(error);
                std::thread::yield_now();
            }
            result => return result,
        }
    }
    unreachable!("the loop returns every outcome")
}

fn add_retrying_locks(path: &Path, name: &str, server: &McpServer) -> Result<bool, McpConfigError> {
    retrying_locks(|| McpConfig::add(path, name, server))
}

fn update_retrying_locks(
    path: &Path,
    name: &str,
    patch: &Map<String, Value>,
) -> Result<(), McpConfigError> {
    retrying_locks(|| McpConfig::update(path, name, patch))
}

#[test]
fn trusted_layers_and_edits_match_pi() {
    let temp = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
    let (agent, cwd) = agent_and_project(temp.path());

    let missing = McpConfig::load(&agent, &cwd, true);
    assert_eq!(missing.servers, Vec::new());
    assert!(missing.errors.is_empty());
    assert!(missing.auto_enable_codemode);

    write(
        &agent.path().join("mcp.json"),
        &json!({
            "mcpServers": {
                "stdio": {
                    "command": "server",
                    "args": ["--flag"],
                    "env": {"TOKEN": "${TOKEN}"},
                    "cwd": "work",
                    "enabled": false,
                    "timeout": 12.5,
                    "protocol": "2026-07-28",
                    "exposure": "direct",
                    "toolExposure": {"exact": "hidden", "get_*": "codemode-deferred"},
                    "future": {"kept": true}
                },
                "http": {
                    "url": "https://example.com/mcp",
                    "headers": {"Authorization": "Bearer ${TOKEN}"},
                    "oauth": {
                        "clientId": "client",
                        "clientSecret": "${CLIENT_SECRET}",
                        "callbackPort": 65535,
                        "callbackUrl": "http://127.0.0.1:65535/callback",
                        "scope": "read write",
                        "clientRegistration": "auto",
                        "authServerMetadataUrl": "https://idp.example/metadata"
                    }
                },
                "bad": {"args": ["no command"]},
                "bad name": {"command": "x"}
            }
        })
        .to_string(),
    );

    let loaded = McpConfig::load(&agent, &cwd, false);
    assert!(loaded.auto_enable_codemode);
    assert_eq!(loaded.errors.len(), 2);
    assert!(
        loaded.errors[0].to_string().contains(
            "server \"bad\" needs either \"command\" (stdio) or \"url\" (streamable HTTP)"
        ),
        "{}",
        loaded.errors[0]
    );
    assert!(
        loaded.errors[1]
            .to_string()
            .contains("invalid server name \"bad name\""),
        "{}",
        loaded.errors[1]
    );
    assert_eq!(loaded.servers.len(), 2);

    let stdio = &loaded.servers[0];
    assert_eq!(stdio.name, "stdio");
    assert!(!stdio.enabled);
    assert_eq!(stdio.timeout_seconds, 12.5);
    assert_eq!(stdio.protocol, McpProtocol::Stateless);
    assert_eq!(stdio.exposure, Exposure::Direct);
    assert_eq!(stdio.exposure_for_tool("exact"), Exposure::Hidden);
    assert_eq!(stdio.exposure_for_tool("get_thing"), Exposure::Codemode);
    match &stdio.transport {
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            assert_eq!(command, "server");
            assert_eq!(args, &vec!["--flag".to_owned()]);
            assert_eq!(env["TOKEN"], json!("${TOKEN}"));
            assert_eq!(cwd.as_deref(), Some(Path::new("work")));
        }
        McpTransport::Http { .. } => panic!("wrong transport"),
    }

    let http = &loaded.servers[1];
    match &http.transport {
        McpTransport::Http {
            url,
            headers,
            oauth,
            auth_provider,
        } => {
            assert_eq!(url.as_str(), "https://example.com/mcp");
            assert_eq!(headers["Authorization"], json!("Bearer ${TOKEN}"));
            let oauth = oauth.as_ref().unwrap_or_else(|| panic!("missing oauth"));
            assert_eq!(oauth.callback_port, Some(65_535));
            assert_eq!(oauth.client_registration.as_str(), "auto");
            assert!(auth_provider.is_none());
        }
        McpTransport::Stdio { .. } => panic!("wrong transport"),
    }

    let debug = format!("{http:?}");
    assert!(debug.contains("<redacted>"));
    assert!(!debug.contains("Bearer ${TOKEN}"));
    assert!(!debug.contains("${CLIENT_SECRET}"));

    let project_path = project_config_dir(&cwd).join("mcp.json");
    write(
        &project_path,
        &json!({
            "autoEnableCodemode": false,
            "mcpServers": {
                "http": {
                    "exposure": "hidden",
                    "toolExposure": {"exact": "direct"}
                }
            }
        })
        .to_string(),
    );

    let untrusted = McpConfig::load(&agent, &cwd, false);
    assert_eq!(untrusted.servers.len(), 2);
    assert_eq!(untrusted.servers[1].exposure, Exposure::Codemode);
    assert!(untrusted.servers[1].override_path.is_none());
    assert!(untrusted.auto_enable_codemode);

    let trusted = McpConfig::load(&agent, &cwd, true);
    assert_eq!(trusted.servers.len(), 2);
    assert!(!trusted.auto_enable_codemode);
    let overridden = &trusted.servers[1];
    assert_eq!(overridden.exposure, Exposure::Hidden);
    assert_eq!(overridden.exposure_for_tool("exact"), Exposure::Direct);
    assert_eq!(
        overridden.override_path.as_deref(),
        Some(project_path.as_path())
    );
    assert!(!overridden.project);
    match &overridden.transport {
        McpTransport::Http { headers, .. } => {
            assert_eq!(headers["Authorization"], json!("Bearer ${TOKEN}"));
        }
        McpTransport::Stdio { .. } => panic!("wrong transport"),
    }

    write(
        &project_path,
        &json!({
            "mcpServers": {
                "stdio": {"command": "project-server", "exposure": "deferred"}
            }
        })
        .to_string(),
    );
    let replaced = McpConfig::load(&agent, &cwd, true);
    assert_eq!(replaced.servers.len(), 2);
    assert_eq!(replaced.servers[0].name, "stdio");
    assert!(replaced.servers[0].project);
    assert_eq!(replaced.servers[0].source, project_path);
    assert_eq!(replaced.servers[0].exposure, Exposure::Deferred);
    match &replaced.servers[0].transport {
        McpTransport::Stdio { command, .. } => assert_eq!(command, "project-server"),
        McpTransport::Http { .. } => panic!("wrong transport"),
    }

    write(
        &agent.path().join("mcp.json"),
        &json!({
            "autoEnableCodemode": false,
            "mcpServers": {
                "one": {
                    "url": "https://one.example/mcp",
                    "headers": {"Authorization": "Bearer user"}
                },
                "dash-name": {"command": "dash"},
                "dash_name": {"command": "collision"},
                "port-low": {
                    "url": "https://low.example/mcp",
                    "oauth": {"callbackPort": 1}
                },
                "port-high": {
                    "url": "https://high.example/mcp",
                    "oauth": {"callbackPort": 65535}
                },
                "port-zero": {
                    "url": "https://zero.example/mcp",
                    "oauth": {"callbackPort": 0}
                },
                "port-too-high": {
                    "url": "https://too-high.example/mcp",
                    "oauth": {"callbackPort": 65536}
                },
                "sse": {"type": "sse", "url": "https://sse.example/mcp"},
                "mismatch": {"type": "stdio", "url": "https://wrong.example/mcp"},
                "loop-auth": {
                    "url": "http://127.0.0.1/mcp",
                    "auth": {"provider": "user-provider"}
                },
                "bad-auth": {
                    "url": "http://example.com/mcp",
                    "auth": {"provider": "user-provider"}
                }
            }
        })
        .to_string(),
    );
    write(
        &project_path,
        &json!({
            "autoEnableCodemode": true,
            "mcpServers": {
                "one": {"exposure": "direct"},
                "missing": {"enabled": false},
                "loop-auth": {
                    "url": "http://127.0.0.1/mcp",
                    "auth": {"provider": "user-provider"}
                }
            }
        })
        .to_string(),
    );
    let layered = McpConfig::load(&agent, &cwd, true);
    let names: Vec<&str> = layered
        .servers
        .iter()
        .map(|server| server.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["one", "dash-name", "port-low", "port-high", "loop-auth"]
    );
    assert!(layered.auto_enable_codemode);
    assert_eq!(layered.servers[0].exposure, Exposure::Direct);
    assert_eq!(
        layered.servers[0].override_path.as_deref(),
        Some(project_path.as_path())
    );
    let messages = layered
        .errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    for expected in [
        r#"server "dash_name" conflicts with "dash-name""#,
        r#"server "port-zero": oauth.callbackPort must be a port number"#,
        r#"server "port-too-high": oauth.callbackPort must be a port number"#,
        "legacy SSE transport is not supported",
        r#"server "mismatch" needs either"#,
        r#"server "bad-auth": auth requires an https URL"#,
        r#"server "missing" needs "command" or "url", or a global server to override"#,
        r#"server "loop-auth": auth is only allowed in the global mcp.json"#,
    ] {
        assert!(
            messages.contains(expected),
            "missing {expected:?} in:\n{messages}"
        );
    }
    match &layered.servers[0].transport {
        McpTransport::Http { headers, .. } => {
            assert_eq!(headers["Authorization"], json!("Bearer user"));
        }
        McpTransport::Stdio { .. } => panic!("wrong transport"),
    }

    write(
        &project_path,
        &json!({
            "mcpServers": {
                "one": {"exposure": "hidden", "description": "not allowed"}
            }
        })
        .to_string(),
    );
    let invalid_override = McpConfig::load(&agent, &cwd, true);
    assert!(
        invalid_override.errors.iter().any(|error| error
            .to_string()
            .contains("an override can only set enabled, exposure, toolExposure")),
        "{}",
        invalid_override
            .errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(
                "
"
            )
    );
    assert_eq!(invalid_override.servers[0].exposure, Exposure::Codemode);
    assert!(invalid_override.servers[0].override_path.is_none());

    let edit_path = temp.path().join("edits").join("mcp.json");
    assert!(matches!(McpConfig::remove(&edit_path, "alpha"), Ok(false)));

    let mut alpha = McpServer::stdio("alpha", "run");
    if let McpTransport::Stdio { args, env, cwd, .. } = &mut alpha.transport {
        args.push("--flag".to_owned());
        env.insert("TOKEN".to_owned(), json!("${TOKEN}"));
        *cwd = Some(std::path::PathBuf::from("work"));
    }
    alpha.description = Some("Alpha server".to_owned());
    alpha.timeout_seconds = 12.5;
    alpha.protocol = McpProtocol::Stateless;
    alpha.exposure = Exposure::Direct;
    alpha
        .tool_exposure
        .push(("get_*".to_owned(), Exposure::Deferred));

    assert!(matches!(
        McpConfig::add(&edit_path, "alpha", &alpha),
        Ok(false)
    ));
    assert_eq!(
        read(&edit_path),
        "{\n  \"mcpServers\": {\n    \"alpha\": {\n      \"command\": \"run\",\n      \"args\": [\n        \"--flag\"\n      ],\n      \"env\": {\n        \"TOKEN\": \"${TOKEN}\"\n      },\n      \"cwd\": \"work\",\n      \"description\": \"Alpha server\",\n      \"timeout\": 12.5,\n      \"protocol\": \"2026-07-28\",\n      \"exposure\": \"direct\",\n      \"toolExposure\": {\n        \"get_*\": \"deferred\"\n      }\n    }\n  }\n}\n"
    );

    let mut replacement = McpServer::stdio("alpha", "replacement");
    replacement.exposure = Exposure::Hidden;
    assert!(matches!(
        McpConfig::add(&edit_path, "alpha", &replacement),
        Ok(true)
    ));
    let after_replace = read(&edit_path);
    assert!(after_replace.contains("\"command\": \"replacement\""));
    assert!(!after_replace.contains("\"description\""));

    write(
        &edit_path,
        "\u{feff}{\n\t\"mcpServers\": {\n\t\t\"alpha\": {\n\t\t\t\"command\": \"run\",\n\t\t\t\"enabled\": false,\n\t\t\t\"exposure\": \"direct\",\n\t\t\t\"future\": {\"kept\": true}\n\t\t},\n\t\t\"beta\": {\"command\": \"beta\"}\n\t},\n\t\"unrelated\": {\"kept\": [1, 2]}\n}",
    );
    McpConfig::update(
        &edit_path,
        "alpha",
        &patch(&[("enabled", json!(true)), ("exposure", json!("codemode"))]),
    )
    .unwrap_or_else(|error| panic!("update alpha: {error}"));
    assert_eq!(
        read(&edit_path),
        "{\n\t\"mcpServers\": {\n\t\t\"alpha\": {\n\t\t\t\"command\": \"run\",\n\t\t\t\"future\": {\n\t\t\t\t\"kept\": true\n\t\t\t}\n\t\t},\n\t\t\"beta\": {\n\t\t\t\"command\": \"beta\"\n\t\t}\n\t},\n\t\"unrelated\": {\n\t\t\"kept\": [\n\t\t\t1,\n\t\t\t2\n\t\t]\n\t}\n}\n"
    );

    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"alpha\": {\n      \"enabled\": false,\n      \"exposure\": \"hidden\"\n    }\n  }\n}",
    );
    McpConfig::update(
        &edit_path,
        "alpha",
        &patch(&[("enabled", json!(true)), ("exposure", json!("codemode"))]),
    )
    .unwrap_or_else(|error| panic!("update override: {error}"));
    assert_eq!(
        read(&edit_path),
        "{\n  \"mcpServers\": {\n    \"alpha\": {\n      \"enabled\": true,\n      \"exposure\": \"codemode\"\n    }\n  }\n}\n"
    );

    assert!(matches!(
        McpConfig::update(&edit_path, "missing", &patch(&[("enabled", json!(false))])),
        Err(McpConfigError::Invalid { .. })
    ));
    assert!(matches!(
        McpConfig::update(
            &edit_path,
            "alpha",
            &patch(&[("exposure", json!("not-an-exposure"))]),
        ),
        Err(McpConfigError::Invalid { .. })
    ));
    assert!(matches!(
        McpConfig::update(&edit_path, "alpha", &patch(&[("toolExposure", json!({}))]),),
        Err(McpConfigError::Invalid { .. })
    ));

    assert!(matches!(McpConfig::remove(&edit_path, "alpha"), Ok(true)));
    assert!(!read(&edit_path).contains("\"alpha\""));
    assert!(matches!(McpConfig::remove(&edit_path, "alpha"), Ok(false)));

    write(&edit_path, "not json");
    assert!(matches!(
        McpConfig::add(&edit_path, "alpha", &replacement),
        Err(McpConfigError::Invalid { .. })
    ));
    assert_eq!(read(&edit_path), "not json");

    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"alpha\": {\"command\": \"alpha\"},\n    \"beta\": {\"command\": \"beta\"}\n  },\n  \"unrelated\": \"before\"\n}",
    );
    assert!(matches!(
        McpConfig::add(&edit_path, "alpha", &replacement),
        Ok(true)
    ));
    let positioned = read(&edit_path);
    assert!(
        positioned.find("\"alpha\"") < positioned.find("\"beta\""),
        "{positioned}"
    );
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"alpha\": {\"command\": \"alpha\"},\n    \"beta\": {\"command\": \"beta\"}\n  },\n  \"unrelated\": \"external\"\n}",
    );
    McpConfig::update(&edit_path, "beta", &patch(&[("enabled", json!(false))]))
        .unwrap_or_else(|error| panic!("update beta: {error}"));
    let reloaded = read(&edit_path);
    assert!(reloaded.contains("\"unrelated\": \"external\""));
    assert!(reloaded.contains("\"enabled\": false"));

    // A name that collides with an existing namespace is a conflict and
    // leaves the file unchanged.
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"dash-name\": {\"command\": \"alpha\"}\n  }\n}",
    );
    let before_collision = read(&edit_path);
    assert!(matches!(
        McpConfig::add(&edit_path, "dash_name", &McpServer::stdio("dash_name", "y")),
        Err(McpConfigError::Conflict { .. })
    ));
    assert_eq!(read(&edit_path), before_collision);
    assert!(matches!(
        McpConfig::add(&edit_path, "bad name", &McpServer::stdio("bad name", "y")),
        Err(McpConfigError::Invalid { .. })
    ));
    assert_eq!(read(&edit_path), before_collision);

    // Updating an entry that does not validate fails without rewriting.
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"broken\": {\n      \"url\": \"https://example.com/mcp\",\n      \"oauth\": {\"callbackPort\": 65536}\n    }\n  }\n}",
    );
    let before_broken = read(&edit_path);
    assert!(matches!(
        McpConfig::update(&edit_path, "broken", &patch(&[("enabled", json!(false))])),
        Err(McpConfigError::Invalid { .. })
    ));
    assert_eq!(read(&edit_path), before_broken);

    // Invalid UTF-8 in an unrelated string refuses the edit unchanged.
    let invalid_utf8 = b"{\n  \"mcpServers\": {\n    \"alpha\": {\"command\": \"alpha\"}\n  },\n  \"unrelated\": \"bad \xff byte\"\n}\n";
    fs::create_dir_all(
        edit_path
            .parent()
            .unwrap_or_else(|| panic!("missing parent")),
    )
    .unwrap_or_else(|error| panic!("mkdir: {error}"));
    fs::write(&edit_path, invalid_utf8).unwrap_or_else(|error| panic!("write utf8: {error}"));
    assert!(matches!(
        McpConfig::update(&edit_path, "alpha", &patch(&[("enabled", json!(false))])),
        Err(McpConfigError::Invalid { .. })
    ));
    assert_eq!(
        fs::read(&edit_path).unwrap_or_else(|error| panic!("read utf8: {error}")),
        invalid_utf8
    );

    // Unknown members survive an in-place update but not a whole-entry add.
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"alpha\": {\n      \"url\": \"https://example.com/mcp\",\n      \"future\": {\"kept\": true},\n      \"oauth\": {\"callbackPort\": 1, \"futureOauth\": 123},\n      \"auth\": {\"provider\": \"user-provider\", \"futureAuth\": 456}\n    },\n    \"beta\": {\n      \"command\": \"other\",\n      \"futureBeta\": {\"kept\": true}\n    }\n  }\n}",
    );
    let pristine = read(&edit_path);
    McpConfig::update(&edit_path, "alpha", &patch(&[("enabled", json!(false))]))
        .unwrap_or_else(|error| panic!("update keeps unknown: {error}"));
    let updated: Value = serde_json::from_str(&read(&edit_path))
        .unwrap_or_else(|error| panic!("parse updated: {error}"));
    let updated_alpha = &updated["mcpServers"]["alpha"];
    assert_eq!(updated_alpha["future"]["kept"], json!(true));
    assert_eq!(updated_alpha["oauth"]["futureOauth"], json!(123));
    assert_eq!(updated_alpha["auth"]["futureAuth"], json!(456));
    assert_eq!(updated_alpha["enabled"], json!(false));
    assert_eq!(
        updated["mcpServers"]["beta"]["futureBeta"]["kept"],
        json!(true)
    );

    let loaded_alpha = {
        let agent = AgentDir::new(temp.path().join("rt"));
        fs::create_dir_all(agent.path()).unwrap_or_else(|error| panic!("mkdir rt: {error}"));
        fs::copy(&edit_path, agent.path().join("mcp.json"))
            .unwrap_or_else(|error| panic!("copy: {error}"));
        McpConfig::load(&agent, &cwd, false)
            .servers
            .into_iter()
            .find(|server| server.name == "alpha")
            .unwrap_or_else(|| panic!("alpha loads"))
    };
    fs::write(&edit_path, &pristine).unwrap_or_else(|error| panic!("restore: {error}"));
    let mut modified = loaded_alpha;
    modified.timeout_seconds = 30.0;
    assert!(matches!(
        McpConfig::add(&edit_path, "alpha", &modified),
        Ok(true)
    ));
    let replaced_text = read(&edit_path);
    let replaced: Value = serde_json::from_str(&replaced_text)
        .unwrap_or_else(|error| panic!("parse replaced: {error}"));
    let replaced_alpha = &replaced["mcpServers"]["alpha"];
    assert_eq!(replaced_alpha["timeout"], json!(30));
    assert!(replaced_alpha.get("future").is_none(), "{replaced_text}");
    assert!(
        replaced_alpha["oauth"].get("futureOauth").is_none(),
        "{replaced_text}"
    );
    assert!(
        replaced_alpha["auth"].get("futureAuth").is_none(),
        "{replaced_text}"
    );
    assert_eq!(
        replaced["mcpServers"]["beta"]["futureBeta"]["kept"],
        json!(true)
    );

    // Derived equality compares typed fields only: modify, save, reload compares equal.
    {
        let agent = AgentDir::new(temp.path().join("rt-eq"));
        fs::create_dir_all(agent.path()).unwrap_or_else(|error| panic!("mkdir eq: {error}"));
        write(
            &agent.path().join("mcp.json"),
            "{\n  \"mcpServers\": {\n    \"alpha\": {\"command\": \"run\", \"timeout\": 10}\n  }\n}",
        );
        let before = McpConfig::load(&agent, &cwd, false)
            .servers
            .into_iter()
            .find(|server| server.name == "alpha")
            .unwrap_or_else(|| panic!("alpha loads"));
        let mut changed = before.clone();
        changed.timeout_seconds = 30.0;
        assert_ne!(before, changed);
        McpConfig::add(&agent.path().join("mcp.json"), "alpha", &changed)
            .unwrap_or_else(|error| panic!("add eq: {error}"));
        let reloaded = McpConfig::load(&agent, &cwd, false)
            .servers
            .into_iter()
            .find(|server| server.name == "alpha")
            .unwrap_or_else(|| panic!("alpha reloads"));
        assert_eq!(reloaded, changed);
    }

    // Override patches accept exposure aliases and validate server names.
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"alpha\": {\n      \"enabled\": false,\n      \"toolExposure\": {\"*\": \"codemode-deferred\"}\n    }\n  }\n}",
    );
    McpConfig::update(&edit_path, "alpha", &patch(&[("enabled", json!(true))]))
        .unwrap_or_else(|error| panic!("update alias override: {error}"));
    let aliased = read(&edit_path);
    assert!(aliased.contains("codemode-deferred"), "{aliased}");
    write(
        &edit_path,
        "{\n  \"mcpServers\": {\n    \"bad name\": {\"enabled\": false}\n  }\n}",
    );
    let before_bad_name = read(&edit_path);
    assert!(matches!(
        McpConfig::update(&edit_path, "bad name", &patch(&[("enabled", json!(true))])),
        Err(McpConfigError::Invalid { .. })
    ));
    assert_eq!(read(&edit_path), before_bad_name);

    // New MCP files are owner-only because they can carry secrets.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let private_path = temp.path().join("private").join("mcp.json");
        McpConfig::add(&private_path, "alpha", &replacement)
            .unwrap_or_else(|error| panic!("add private: {error}"));
        let mode = fs::metadata(&private_path)
            .unwrap_or_else(|error| panic!("metadata: {error}"))
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "mode {mode:o}");
    }

    // Debug redacts secrets everywhere they can appear.
    let mut secret_server = McpServer::http(
        "alpha",
        "https://secret-user:secret-password@example.com/secret-path?key=secret-query-token#secret-fragment"
            .parse()
            .unwrap_or_else(|error| panic!("url: {error}")),
    );
    let mut oauth = ovo_config::mcp::McpOAuth::default();
    oauth.client_secret = Some(secrecy::SecretString::from(
        "secret-client-value".to_owned(),
    ));
    oauth.auth_server_metadata_url = Some(
        "https://idp.example/metadata?token=secret-metadata-token"
            .parse()
            .unwrap_or_else(|error| panic!("url: {error}")),
    );
    if let McpTransport::Http {
        oauth: slot,
        headers,
        ..
    } = &mut secret_server.transport
    {
        *slot = Some(oauth);
        headers.insert(
            "Authorization".to_owned(),
            Value::String("Bearer secret-header-value".to_owned()),
        );
    }
    let mut stdio_secret = McpServer::stdio("beta", "run");
    if let McpTransport::Stdio { args, env, .. } = &mut stdio_secret.transport {
        args.push("--token=secret-arg-value".to_owned());
        env.insert(
            "KEY".to_owned(),
            Value::String("secret-env-value".to_owned()),
        );
    }
    let cases: [(&McpServer, &[&str]); 2] = [
        (
            &secret_server,
            &[
                "secret-user",
                "secret-password",
                "secret-path",
                "secret-query-token",
                "secret-fragment",
                "secret-client-value",
                "secret-metadata-token",
                "secret-header-value",
            ],
        ),
        (&stdio_secret, &["secret-arg-value", "secret-env-value"]),
    ];
    for (server, sentinels) in cases {
        let debug = format!("{server:?}");
        for sentinel in sentinels {
            assert!(!debug.contains(sentinel), "{sentinel} in {debug}");
        }
    }

    // Debug prints the exact URL origin of an IPv6 loopback server.
    let ipv6_server = McpServer::http(
        "gamma",
        "http://secret-v6-user:secret-v6-pass@[::1]:8080/secret-v6-path?secret-v6-query#secret-v6-fragment"
            .parse()
            .unwrap_or_else(|error| panic!("url: {error}")),
    );
    let ipv6_debug = format!("{ipv6_server:?}");
    assert!(ipv6_debug.contains("http://[::1]:8080"), "{ipv6_debug}");
    for sentinel in [
        "secret-v6-user",
        "secret-v6-pass",
        "secret-v6-path",
        "secret-v6-query",
        "secret-v6-fragment",
    ] {
        assert!(!ipv6_debug.contains(sentinel), "{sentinel} in {ipv6_debug}");
    }

    // A trusted project entry carrying both url and auth keys is rejected
    // whatever transport validates, and the global definition survives.
    {
        let scoped = temp.path().join("scope");
        let scope_agent = AgentDir::new(scoped.join("agent"));
        let scope_cwd = scoped.join("project");
        fs::create_dir_all(scope_agent.path()).unwrap_or_else(|error| panic!("mkdir: {error}"));
        fs::create_dir_all(project_config_dir(&scope_cwd))
            .unwrap_or_else(|error| panic!("mkdir: {error}"));
        write(
            &scope_agent.path().join("mcp.json"),
            &json!({"mcpServers": {"svc": {"command": "global-command"}}}).to_string(),
        );
        write(
            &project_config_dir(&scope_cwd).join("mcp.json"),
            &json!({"mcpServers": {"svc": {
                "type": "stdio",
                "command": "project-command",
                "url": "https://example.com/mcp",
                "auth": {"provider": "user-provider"}
            }}})
            .to_string(),
        );
        let scoped_load = McpConfig::load(&scope_agent, &scope_cwd, true);
        let svc = scoped_load
            .servers
            .iter()
            .find(|server| server.name == "svc")
            .unwrap_or_else(|| panic!("global svc survives: {:?}", scoped_load.errors));
        match &svc.transport {
            McpTransport::Stdio { command, .. } => assert_eq!(command, "global-command"),
            McpTransport::Http { .. } => panic!("wrong transport"),
        }
        assert!(
            scoped_load.errors.iter().any(|error| error
                .to_string()
                .contains("auth is only allowed in the global")),
            "{:?}",
            scoped_load.errors
        );
    }

    // A target whose parent denies traversal is an I/O failure, not absence.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let blocked = temp.path().join("blocked").join("mcp.json");
        fs::create_dir_all(blocked.parent().unwrap_or_else(|| panic!("missing parent")))
            .unwrap_or_else(|error| panic!("mkdir: {error}"));
        write(
            &blocked,
            "{\n  \"mcpServers\": {\n    \"alpha\": {\"command\": \"alpha\"}\n  }\n}",
        );
        fs::set_permissions(
            blocked.parent().unwrap_or_else(|| panic!("missing parent")),
            fs::Permissions::from_mode(0o000),
        )
        .unwrap_or_else(|error| panic!("chmod: {error}"));
        // Root reads through any mode; only then is the refusal untestable.
        if fs::read(&blocked).is_err() {
            assert!(matches!(
                McpConfig::remove(&blocked, "alpha"),
                Err(McpConfigError::Io { .. })
            ));
        }
        fs::set_permissions(
            blocked.parent().unwrap_or_else(|| panic!("missing parent")),
            fs::Permissions::from_mode(0o700),
        )
        .unwrap_or_else(|error| panic!("chmod back: {error}"));
    }

    let race_path = temp.path().join("race").join("mcp.json");
    let barrier = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        for index in 0..2 {
            let barrier = &barrier;
            let race_path = &race_path;
            scope.spawn(move || {
                barrier.wait();
                for round in 0..8 {
                    let name = format!("server-{index}");
                    let server = McpServer::stdio(&name, format!("command-{round}"));
                    add_retrying_locks(race_path, &name, &server)
                        .unwrap_or_else(|error| panic!("racing add: {error}"));
                    update_retrying_locks(
                        race_path,
                        &name,
                        &patch(&[("enabled", json!(round % 2 == 0))]),
                    )
                    .unwrap_or_else(|error| panic!("racing update: {error}"));
                }
            });
        }
        barrier.wait();
    });
    let raced = McpConfig::load(&AgentDir::new(temp.path().join("race")), &cwd, false);
    assert!(raced.errors.is_empty(), "{:?}", raced.errors);
    let mut raced_names: Vec<&str> = raced
        .servers
        .iter()
        .map(|server| server.name.as_str())
        .collect();
    raced_names.sort_unstable();
    assert_eq!(raced_names, ["server-0", "server-1"]);

    let lock_path = temp.path().join("locked").join("mcp.json");
    fs::create_dir_all(
        lock_path
            .parent()
            .unwrap_or_else(|| panic!("missing parent")),
    )
    .unwrap_or_else(|error| panic!("mkdir locked parent: {error}"));
    fs::create_dir(format!("{}.lock", lock_path.display()))
        .unwrap_or_else(|error| panic!("create lock: {error}"));
    assert!(matches!(
        McpConfig::add(&lock_path, "alpha", &replacement),
        Err(McpConfigError::Lock { .. })
    ));
}
