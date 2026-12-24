//! MCP configuration integration tests.

use std::fs;
use std::path::Path;

use ovo_config::mcp::{Exposure, McpConfig, McpProtocol, McpTransport};
use ovo_config::{AgentDir, project_config_dir};
use serde_json::json;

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

#[test]
fn trusted_layers_and_edits_match_pi() {
    let temp = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
    let (agent, cwd) = agent_and_project(temp.path());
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
}
