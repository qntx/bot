//! `MCP-CONFIG` vector replay.

// parity: MCP-CONFIG

use std::fs;
use std::path::{Path, PathBuf};

use ovo_config::mcp::{
    Exposure, McpClientRegistration, McpConfig, McpOAuth, McpProtocol, McpServer, McpTransport,
};
use ovo_config::{AgentDir, project_config_dir};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value, json};
use url::Url;

fn canonical_root(root: &Path) -> PathBuf {
    fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf())
}

fn mask_text(text: &str, root: &Path) -> String {
    let canonical = canonical_root(root).to_string_lossy().into_owned();
    let raw = root.to_string_lossy().into_owned();
    text.replace(&canonical, "$ROOT")
        .replace(&raw, "$ROOT")
        .replace("$ROOT/project/.ovo", "$ROOT/project/.pi")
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
        other => other.clone(),
    }
}

fn write_file(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap_or_else(|| panic!("missing parent")))
        .unwrap_or_else(|error| panic!("mkdir {}: {error}", path.display()));
    fs::write(path, content).unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

fn file_snapshot(path: &Path) -> Value {
    fs::read_to_string(path).map_or_else(|_| Value::Null, |text| json!({ "text": text }))
}

fn exposure_of(text: &str) -> Exposure {
    match text {
        "deferred" => Exposure::Deferred,
        "direct" => Exposure::Direct,
        "hidden" => Exposure::Hidden,
        _ => Exposure::Codemode,
    }
}

fn oauth_input(value: &Map<String, Value>) -> McpOAuth {
    use secrecy::SecretString;
    let mut oauth = McpOAuth::default();
    if let Some(client_id) = value.get("clientId").and_then(Value::as_str) {
        oauth.client_id = Some(client_id.to_owned());
    }
    if let Some(secret) = value.get("clientSecret").and_then(Value::as_str) {
        oauth.client_secret = Some(SecretString::from(secret.to_owned()));
    }
    if let Some(port) = value.get("callbackPort").and_then(Value::as_u64) {
        oauth.callback_port = u16::try_from(port).ok();
    }
    if let Some(callback) = value.get("callbackUrl").and_then(Value::as_str) {
        oauth.callback_url = Url::parse(callback).ok();
    }
    if let Some(scope) = value.get("scope").and_then(Value::as_str) {
        oauth.scope = Some(scope.to_owned());
    }
    if let Some(client_name) = value.get("clientName").and_then(Value::as_str) {
        oauth.client_name = Some(client_name.to_owned());
    }
    if let Some(registration) = value.get("clientRegistration").and_then(Value::as_str) {
        oauth.client_registration = match registration {
            "dcr" => McpClientRegistration::Dcr,
            "cimd" => McpClientRegistration::Cimd,
            _ => McpClientRegistration::Auto,
        };
    }
    if let Some(metadata) = value.get("authServerMetadataUrl").and_then(Value::as_str) {
        oauth.auth_server_metadata_url = Url::parse(metadata).ok();
    }
    oauth
}

fn input_server(name: &str, value: &Value) -> McpServer {
    let object = value.as_object().cloned().unwrap_or_default();
    let mut server = object.get("url").and_then(Value::as_str).map_or_else(
        || {
            let command = object
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            McpServer::stdio(name, command)
        },
        |url| {
            McpServer::http(
                name,
                Url::parse(url).unwrap_or_else(|error| panic!("url {url}: {error}")),
            )
        },
    );
    if let Some(description) = object.get("description").and_then(Value::as_str) {
        server.description = Some(description.to_owned());
    }
    if let Some(enabled) = object.get("enabled").and_then(Value::as_bool) {
        server.enabled = enabled;
    }
    if let Some(timeout) = object.get("timeout").and_then(Value::as_f64) {
        server.timeout_seconds = timeout;
    }
    if object.get("protocol").and_then(Value::as_str) == Some("2026-07-28") {
        server.protocol = McpProtocol::Stateless;
    }
    if let Some(exposure) = object.get("exposure").and_then(Value::as_str) {
        server.exposure = exposure_of(exposure);
    }
    if let Some(tool_exposure) = object.get("toolExposure").and_then(Value::as_object) {
        server.tool_exposure = tool_exposure
            .iter()
            .map(|(tool, value)| {
                (
                    tool.clone(),
                    exposure_of(value.as_str().unwrap_or_default()),
                )
            })
            .collect();
    }
    match &mut server.transport {
        McpTransport::Stdio { args, env, cwd, .. } => {
            if let Some(items) = object.get("args").and_then(Value::as_array) {
                *args = items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect();
            }
            if let Some(values) = object.get("env").and_then(Value::as_object) {
                env.clone_from(values);
            }
            if let Some(dir) = object.get("cwd").and_then(Value::as_str) {
                *cwd = Some(PathBuf::from(dir));
            }
        }
        McpTransport::Http {
            headers,
            oauth,
            auth_provider,
            ..
        } => {
            if let Some(values) = object.get("headers").and_then(Value::as_object) {
                headers.clone_from(values);
            }
            if let Some(value) = object.get("oauth").and_then(Value::as_object) {
                *oauth = Some(oauth_input(value));
            }
            if let Some(provider) = object
                .get("auth")
                .and_then(Value::as_object)
                .and_then(|auth| auth.get("provider"))
                .and_then(Value::as_str)
            {
                *auth_provider = Some(provider.to_owned());
            }
        }
    }
    server
}

fn oauth_output(oauth: &McpOAuth) -> Value {
    use secrecy::ExposeSecret;
    json!({
        "clientId": oauth.client_id,
        "clientSecret": oauth.client_secret.as_ref().map(|secret| secret.expose_secret().to_owned()),
        "callbackPort": oauth.callback_port,
        "callbackUrl": oauth.callback_url.as_ref().map(|url| url.as_str().to_owned()),
        "scope": oauth.scope,
        "clientName": oauth.client_name,
        "clientRegistration": oauth.client_registration.as_str(),
        "authServerMetadataUrl": oauth.auth_server_metadata_url.as_ref().map(|url| url.as_str().to_owned()),
    })
}

fn timeout_value(timeout: f64) -> Value {
    serde_json::Number::from_f64(timeout).map_or(Value::Null, Value::Number)
}

fn server_output(server: &McpServer) -> Value {
    let mut value = json!({
        "name": server.name,
        "source": server.source.to_string_lossy(),
        "scope": if server.project { "project" } else { "global" },
        "override": server.override_path.as_ref().map(|path| path.to_string_lossy().into_owned()),
        "description": server.description,
        "enabled": server.enabled,
        "timeout": timeout_value(server.timeout_seconds),
        "protocol": server.protocol.as_str(),
        "exposure": server.exposure.as_str(),
        "toolExposure": server
            .tool_exposure
            .iter()
            .map(|(tool, exposure)| json!([tool, exposure.as_str()]))
            .collect::<Vec<_>>(),
    });
    let object = value
        .as_object_mut()
        .unwrap_or_else(|| panic!("server object"));
    match &server.transport {
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            object.insert("transport".to_owned(), Value::String("stdio".to_owned()));
            object.insert("command".to_owned(), Value::String(command.clone()));
            object.insert(
                "args".to_owned(),
                Value::Array(args.iter().cloned().map(Value::String).collect()),
            );
            object.insert("env".to_owned(), Value::Object(env.clone()));
            object.insert(
                "cwd".to_owned(),
                cwd.as_ref()
                    .and_then(|dir| dir.to_str())
                    .map_or(Value::Null, |dir| Value::String(dir.to_owned())),
            );
            object.insert("url".to_owned(), Value::Null);
            object.insert("headers".to_owned(), Value::Object(Map::new()));
            object.insert("oauth".to_owned(), Value::Null);
            object.insert("authProvider".to_owned(), Value::Null);
        }
        McpTransport::Http {
            url,
            headers,
            oauth,
            auth_provider,
        } => {
            object.insert("transport".to_owned(), Value::String("http".to_owned()));
            object.insert("command".to_owned(), Value::Null);
            object.insert("args".to_owned(), Value::Array(Vec::new()));
            object.insert("env".to_owned(), Value::Object(Map::new()));
            object.insert("cwd".to_owned(), Value::Null);
            object.insert("url".to_owned(), Value::String(url.as_str().to_owned()));
            object.insert("headers".to_owned(), Value::Object(headers.clone()));
            object.insert(
                "oauth".to_owned(),
                oauth.as_ref().map_or(Value::Null, oauth_output),
            );
            object.insert(
                "authProvider".to_owned(),
                auth_provider
                    .as_ref()
                    .map_or(Value::Null, |provider| Value::String(provider.clone())),
            );
        }
    }
    value
}

fn load_output(config: &McpConfig, tools: &[String]) -> Value {
    let mut exposures = Vec::new();
    for server in &config.servers {
        for tool in tools {
            exposures.push(json!({
                "server": server.name,
                "tool": tool,
                "exposure": server.exposure_for_tool(tool).as_str(),
            }));
        }
    }
    json!({
        "servers": config.servers.iter().map(server_output).collect::<Vec<_>>(),
        "autoEnableCodemode": config.auto_enable_codemode,
        "errors": config.errors.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "exposures": exposures,
    })
}

fn paths(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (
        root.join("agent").join("mcp.json"),
        project_config_dir(&root.join("project")).join("mcp.json"),
        root.join("target").join("mcp.json"),
    )
}

fn snapshot(root: &Path) -> Value {
    let (global, project, target) = paths(root);
    json!({
        "global": file_snapshot(&global),
        "project": file_snapshot(&project),
        "target": file_snapshot(&target),
    })
}

/// Re-serialize the URL-typed fields of pi's entries through ovo's parser, the
/// documented `url-normalization` difference.
fn normalize_expected_urls(value: &mut Value) {
    let Some(servers) = value.get_mut("servers").and_then(Value::as_array_mut) else {
        return;
    };
    for server in servers {
        if let Some(text) = server.get("url").and_then(Value::as_str)
            && let Ok(url) = Url::parse(text)
        {
            server["url"] = Value::String(url.as_str().to_owned());
        }
        if let Some(oauth) = server.get_mut("oauth").and_then(Value::as_object_mut) {
            for key in ["callbackUrl", "authServerMetadataUrl"] {
                if let Some(text) = oauth.get(key).and_then(Value::as_str)
                    && let Ok(url) = Url::parse(text)
                {
                    oauth.insert(key.to_owned(), Value::String(url.as_str().to_owned()));
                }
            }
        }
    }
}

fn compare_errors(actual: &[Value], expected: &[Value], engine: bool, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: error count\nactual: {actual:?}\nexpected: {expected:?}"
    );
    for (actual, expected) in actual.iter().zip(expected.iter()) {
        if actual == expected {
            continue;
        }
        assert!(
            engine,
            "{label}: error\nactual: {actual}\nexpected: {expected}"
        );
        let marker = "mcp.json: ";
        let prefix = |value: &Value| {
            value.as_str().and_then(|text| {
                text.find(marker)
                    .map(|index| text[..index + marker.len()].to_owned())
            })
        };
        assert_eq!(
            prefix(actual),
            prefix(expected),
            "{label}: error path prefix"
        );
        let end = prefix(expected).map_or(0, |text| text.len());
        assert!(
            expected.as_str().is_some_and(|text| text.len() > end),
            "{label}: expected error has no engine message"
        );
    }
}

#[test]
fn config_mcp_vectors() {
    for case in vector_cases("vectors/config/mcp.json") {
        let name = case["name"].as_str().unwrap_or_default().to_owned();
        let classes: Vec<&str> = case["classes"].as_array().map_or_else(Vec::new, |items| {
            items.iter().filter_map(Value::as_str).collect()
        });
        let root = tempfile::tempdir().unwrap_or_else(|error| panic!("{name}: tempdir: {error}"));
        let canonical = canonical_root(root.path());
        let (global, project, target) = paths(root.path());
        if let Some(files) = case["input"]["files"].as_object() {
            for (scope, path) in [
                ("global", &global),
                ("project", &project),
                ("target", &target),
            ] {
                if let Some(content) = files.get(scope).and_then(Value::as_str) {
                    write_file(
                        path,
                        &content.replace("$ROOT", canonical.to_string_lossy().as_ref()),
                    );
                }
            }
        }
        let agent = AgentDir::new(root.path().join("agent"));
        let cwd = root.path().join("project");
        let mut last_files: Option<Value> = None;
        for (index, step) in case["input"]["steps"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let label = format!("case {name} step {index}");
            let op = step["op"].as_str().unwrap_or_default();
            let mut actual = Map::new();
            let result: Result<Value, String> = match op {
                "load" => {
                    let tools: Vec<String> =
                        step["tools"].as_array().map_or_else(Vec::new, |items| {
                            items
                                .iter()
                                .filter_map(|item| item.as_str().map(str::to_owned))
                                .collect()
                        });
                    let loaded = McpConfig::load(
                        &agent,
                        &cwd,
                        step["trusted"].as_bool().unwrap_or_default(),
                    );
                    Ok(load_output(&loaded, &tools))
                }
                "add" => {
                    let server_name = step["name"].as_str().unwrap_or_default();
                    let server = input_server(server_name, &step["server"]);
                    McpConfig::add(&target, server_name, &server)
                        .map(|replaced| json!({ "replaced": replaced }))
                        .map_err(|error| error.to_string())
                }
                "remove" => McpConfig::remove(&target, step["name"].as_str().unwrap_or_default())
                    .map(|removed| json!({ "removed": removed }))
                    .map_err(|error| error.to_string()),
                "update" => {
                    let patch = step["patch"].as_object().cloned().unwrap_or_default();
                    McpConfig::update(&target, step["name"].as_str().unwrap_or_default(), &patch)
                        .map(|()| json!({ "updated": true }))
                        .map_err(|error| error.to_string())
                }
                "writeFile" => {
                    let path = match step["scope"].as_str().unwrap_or_default() {
                        "global" => &global,
                        "project" => &project,
                        _ => &target,
                    };
                    let content = step["content"].as_str().unwrap_or_default();
                    write_file(
                        path,
                        &content.replace("$ROOT", canonical.to_string_lossy().as_ref()),
                    );
                    Ok(json!({ "written": true }))
                }
                other => panic!("{label}: unknown op {other}"),
            };
            match result {
                Ok(value) => {
                    actual.insert("value".to_owned(), value);
                }
                Err(error) => {
                    actual.insert("error".to_owned(), Value::String(error));
                }
            }
            let files = snapshot(root.path());
            if last_files.as_ref() != Some(&files) {
                actual.insert("files".to_owned(), files.clone());
            }
            last_files = Some(files);
            let expected_step = &case["expected"]["steps"][index];
            let actual = mask_value(&Value::Object(actual), root.path());
            compare_step_masked(expected_step, actual, &classes, &label);
        }
    }
}

fn compare_step_masked(expected: &Value, actual: Value, classes: &[&str], label: &str) {
    let engine = classes.contains(&"engine-error-text");
    let mut expected = expected.clone();
    let mut actual = actual;
    assert_eq!(
        actual.get("error").is_some(),
        expected.get("error").is_some(),
        "{label}: error presence\nactual: {actual}\nexpected: {expected}"
    );
    if !engine {
        assert_eq!(
            actual.get("error"),
            expected.get("error"),
            "{label}: step error"
        );
    }
    if let Some(object) = actual.as_object_mut() {
        object.shift_remove("error");
    }
    if let Some(object) = expected.as_object_mut() {
        object.shift_remove("error");
    }
    if let (Some(actual_value), Some(expected_value)) = (
        actual.get_mut("value").and_then(Value::as_object_mut),
        expected.get_mut("value").and_then(Value::as_object_mut),
    ) {
        if let (Some(actual_errors), Some(expected_errors)) = (
            actual_value.get("errors").and_then(Value::as_array),
            expected_value.get("errors").and_then(Value::as_array),
        ) {
            compare_errors(actual_errors, expected_errors, engine, label);
        }
        actual_value.shift_remove("errors");
        expected_value.shift_remove("errors");
    }
    if classes.contains(&"url-normalization")
        && let Some(value) = expected.get_mut("value")
    {
        normalize_expected_urls(value);
    }
    assert!(
        js_value_eq(&actual, &expected),
        "{label}\nactual: {}\nexpected: {}",
        ovo_ai::json::to_string_pretty(&actual).unwrap_or_default(),
        ovo_ai::json::to_string_pretty(&expected).unwrap_or_default()
    );
}
