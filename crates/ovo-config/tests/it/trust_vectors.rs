//! `CONFIG-TRUST` vector replay.

// parity: CONFIG-TRUST

use std::path::{Path, PathBuf};

use ovo_config::AgentDir;
use ovo_config::settings::DefaultProjectTrust;
use ovo_config::trust::{
    TrustInput, TrustOutcome, TrustStore, has_trust_requiring_project_resources,
    project_trust_options, project_trust_parent, resolve_project_trust,
};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value, json};

fn make_entry(path: &Path, content: &str) {
    if path.as_os_str().to_string_lossy().ends_with('/') {
        std::fs::create_dir_all(path).unwrap_or_else(|e| panic!("mkdir {}: {e}", path.display()));
        return;
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    std::fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn canonical_root(root: &Path) -> PathBuf {
    std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf())
}

fn mask_text(text: &str, root: &Path) -> String {
    let canonical = canonical_root(root).to_string_lossy().into_owned();
    let raw = root.to_string_lossy().into_owned();
    text.replace(&canonical, "$ROOT").replace(&raw, "$ROOT")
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

fn tree(dir: &Path) -> Value {
    fn walk(base: &Path, current: &Path, out: &mut Vec<String>) {
        let mut entries = std::fs::read_dir(current)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", current.display()))
            .flatten()
            .collect::<Vec<_>>();
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let rel = path
                .strip_prefix(base)
                .unwrap_or(path.as_path())
                .to_string_lossy()
                .replace('\\', "/");
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                out.push(format!("{rel}/"));
                walk(base, &path, out);
            } else {
                out.push(rel);
            }
        }
    }
    if !dir.exists() {
        return Value::Null;
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    Value::Array(out.into_iter().map(Value::String).collect())
}

fn files_snapshot(trust_path: &Path, agent: &Path) -> Value {
    let file = if trust_path.exists() {
        let text = std::fs::read_to_string(trust_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", trust_path.display()));
        json!({ "text": text })
    } else {
        Value::Null
    };
    json!({ "file": file, "agentDir": tree(agent) })
}

fn path_json(path: &Path) -> Value {
    Value::String(path.to_string_lossy().replace('\\', "/"))
}

fn decision_json(decision: Option<bool>) -> Value {
    decision.map_or(Value::Null, Value::Bool)
}

fn options_json(cwd: &Path, include_session_only: bool) -> Value {
    project_trust_options(cwd, include_session_only)
        .into_iter()
        .map(|option| {
            let mut object = Map::new();
            object.insert("label".into(), Value::String(option.label));
            object.insert("trusted".into(), Value::Bool(option.trusted));
            object.insert(
                "updates".into(),
                Value::Array(
                    option
                        .updates
                        .into_iter()
                        .map(|update| {
                            json!({
                                "path": path_json(&update.path),
                                "decision": decision_json(update.decision),
                            })
                        })
                        .collect(),
                ),
            );
            if let Some(saved) = option.saved_path {
                object.insert("savedPath".into(), path_json(&saved));
            }
            Value::Object(object)
        })
        .collect::<Vec<_>>()
        .into()
}

fn compare_step_value(actual: Value, expected: &Value, root: &Path, label: &str) {
    let actual = mask_value(&actual, root);
    assert!(
        js_value_eq(&actual, expected),
        "{label}: value differs\nactual: {actual}\nexpected: {expected}"
    );
}

fn compare_error(actual: &str, expected: &str, label: &str) {
    if expected.starts_with("Failed to read trust store ") {
        let marker = "trust.json: ";
        let actual_prefix = actual
            .find(marker)
            .map(|index| &actual[..index + marker.len()]);
        let expected_prefix = expected
            .find(marker)
            .map(|index| &expected[..index + marker.len()]);
        assert_eq!(
            actual_prefix, expected_prefix,
            "{label}: engine error prefix"
        );
        assert!(
            actual_prefix.is_some_and(|prefix| actual.len() > prefix.len()),
            "{label}: missing engine message"
        );
    } else {
        assert_eq!(actual, expected, "{label}: error");
    }
}

fn parse_default(value: &Value) -> DefaultProjectTrust {
    match value.as_str() {
        Some("always") => DefaultProjectTrust::Always,
        Some("never") => DefaultProjectTrust::Never,
        _ => DefaultProjectTrust::Ask,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "vector replay follows the upstream step format directly"
)]
#[test]
fn config_trust_vectors() {
    for case in vector_cases("vectors/config/trust.json") {
        let name = case["name"].as_str().unwrap_or_default().to_owned();
        let root = tempfile::tempdir().unwrap_or_else(|e| panic!("{name}: tempdir: {e}"));
        let root_path = root.path();
        let real_root = canonical_root(root_path);
        let agent = root_path.join("agent");
        let home = root_path.join("home");
        std::fs::create_dir_all(&agent).unwrap_or_else(|e| panic!("{name}: mkdir agent: {e}"));
        std::fs::create_dir_all(&home).unwrap_or_else(|e| panic!("{name}: mkdir home: {e}"));
        let input = &case["input"];
        for entry in input["homeLayout"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            make_entry(&home.join(entry.replace("/.pi/", "/.ovo/")), "");
        }
        for entry in input["layout"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let entry = entry.replace("/.pi/", "/.ovo/");
            if let Some((path, target)) = entry.split_once(" -> ") {
                let link = root_path.join(path);
                if let Some(parent) = link.parent() {
                    std::fs::create_dir_all(parent)
                        .unwrap_or_else(|e| panic!("{name}: mkdir symlink parent: {e}"));
                }
                #[cfg(unix)]
                std::os::unix::fs::symlink(target, &link)
                    .unwrap_or_else(|e| panic!("{name}: symlink: {e}"));
            } else {
                make_entry(&root_path.join(&entry), "");
            }
        }
        let trust_path = agent.join("trust.json");
        if let Some(file) = input["trustFile"].as_str() {
            make_entry(
                &trust_path,
                &file.replace("$ROOT", &real_root.to_string_lossy()),
            );
        }
        let store = TrustStore::new(&AgentDir::new(agent.clone()));
        let mut carried_files = None;
        for (index, step) in input["steps"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let label = format!("{name}:{index}");
            let expected = &case["expected"]["steps"][index];
            let cwd = step["cwd"]
                .as_str()
                .map_or_else(|| root_path.to_path_buf(), |cwd| root_path.join(cwd));
            let op = step["op"].as_str().unwrap_or_default();
            let mut value = None;
            let mut error = None;
            match op {
                "get" => match store.get(&cwd) {
                    Ok(decision) => value = Some(decision_json(decision)),
                    Err(source) => error = Some(source.to_string()),
                },
                "getEntry" => match store.entry(&cwd) {
                    Ok(Some(entry)) => {
                        value = Some(
                            json!({"path": path_json(&entry.path), "decision": entry.decision}),
                        );
                    }
                    Ok(None) => value = Some(Value::Null),
                    Err(source) => error = Some(source.to_string()),
                },
                "set" => {
                    let decision = if step["decision"].is_null() {
                        None
                    } else {
                        step["decision"].as_bool()
                    };
                    if let Err(source) = store.set(&cwd, decision) {
                        error = Some(source.to_string());
                    }
                }
                "setMany" => {
                    let updates = step["updates"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|update| {
                            ovo_config::trust::TrustUpdate::new(
                                root_path.join(update["path"].as_str().unwrap_or_default()),
                                if update["decision"].is_null() {
                                    None
                                } else {
                                    update["decision"].as_bool()
                                },
                            )
                        })
                        .collect::<Vec<_>>();
                    if let Err(source) = store.set_many(&updates) {
                        error = Some(source.to_string());
                    }
                }
                "hasResources" => {
                    value = Some(Value::Bool(has_trust_requiring_project_resources(
                        &cwd, &home,
                    )));
                }
                "options" => {
                    value = Some(options_json(
                        &cwd,
                        step["sessionOnly"].as_bool() == Some(true),
                    ));
                    compare_step_value(
                        project_trust_parent(&cwd).map_or(Value::Null, |path| path_json(&path)),
                        &expected["parent"],
                        root_path,
                        &format!("{label}:parent"),
                    );
                }
                "resolve" => {
                    let mut trust_input = TrustInput::new(cwd.clone(), home.clone());
                    if let Some(override_value) = step.get("override") {
                        trust_input.trust_override = override_value.as_bool();
                    }
                    if let Some(default) = step.get("defaultProjectTrust") {
                        trust_input.default_project_trust = parse_default(default);
                    }
                    // Upstream's no-UI harness prints Ask as false. Require a concrete
                    // Decided outcome whenever an override, stored decision, resources-free
                    // auto-trust, or always/never default determines one; otherwise false
                    // means TrustOutcome::Ask.
                    let must_decide = step.get("override").is_some()
                        || matches!(
                            trust_input.default_project_trust,
                            DefaultProjectTrust::Always | DefaultProjectTrust::Never
                        )
                        || !has_trust_requiring_project_resources(&cwd, &home)
                        || store.get(&cwd).ok().flatten().is_some();
                    match resolve_project_trust(&trust_input, &store) {
                        Ok(TrustOutcome::Decided(decision)) => value = Some(Value::Bool(decision)),
                        Ok(TrustOutcome::Ask) => {
                            value = Some(Value::Bool(false));
                            assert!(!must_decide, "{label}: resolution unexpectedly asked");
                        }
                        Err(source) => error = Some(source.to_string()),
                        Ok(_) => panic!("{label}: unknown trust outcome"),
                    }
                }
                "writeFile" => make_entry(
                    &trust_path,
                    &step["content"]
                        .as_str()
                        .unwrap_or_default()
                        .replace("$ROOT", &real_root.to_string_lossy()),
                ),
                other => panic!("{label}: unknown op {other}"),
            }

            if let Some(actual_error) = error {
                let actual_error = mask_text(&actual_error, root_path);
                compare_error(
                    &actual_error,
                    expected["error"].as_str().unwrap_or_default(),
                    &label,
                );
            } else if let Some(expected_error) = expected["error"].as_str() {
                panic!("{label}: missing error {expected_error}");
            }
            if let Some(actual) = value {
                compare_step_value(actual, &expected["value"], root_path, &label);
            } else if !expected["value"].is_null() {
                panic!("{label}: missing value {}", expected["value"]);
            }

            let actual_files = mask_value(&files_snapshot(&trust_path, &agent), root_path);
            if let Some(expected_files) = expected.get("files") {
                assert!(
                    js_value_eq(&actual_files, expected_files),
                    "{label}: files differ\nactual: {actual_files}\nexpected: {expected_files}"
                );
                carried_files = Some(expected_files.clone());
            } else if let Some(carried) = &carried_files {
                assert!(
                    js_value_eq(&actual_files, carried),
                    "{label}: files changed without an expectation\nactual: {actual_files}\nexpected: {carried}"
                );
            }
        }
    }
}
