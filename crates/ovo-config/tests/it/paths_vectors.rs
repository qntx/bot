//! `CONFIG-PATHS` agent-directory and layout vector replay.

// parity: CONFIG-PATHS

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use ovo_config::{AgentDir, LegacyItem};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Value, json};

fn slash(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn assert_paths(paths: &[PathBuf], expected: &[PathBuf], label: &str) {
    assert_eq!(
        paths.iter().map(|path| slash(path)).collect::<Vec<_>>(),
        expected.iter().map(|path| slash(path)).collect::<Vec<_>>(),
        "{label}"
    );
}

fn check_layout_case(case: &Value) {
    let name = case["name"].as_str().unwrap_or_default();
    let root = tempfile::tempdir().unwrap_or_else(|e| panic!("{name}: tempdir: {e}"));
    let agent_path = root.path().join("agent");
    let cwd = root.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap_or_else(|e| panic!("{name}: mkdir agent: {e}"));
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("{name}: mkdir project: {e}"));
    for (base, input) in [
        (&agent_path, &case["input"]["agent"]),
        (&cwd, &case["input"]["project"]),
    ] {
        if let Some(entries) = input.as_object() {
            for (path, content) in entries {
                let path = path.replace(".pi/", ".ovo/");
                crate::make_entry(&base.join(path), content.as_str().unwrap_or_default());
            }
        }
    }
    let before = json!({ "agent": crate::tree(&agent_path), "project": crate::tree(&cwd) });
    let expected_before = &case["expected"]["before"];
    let expected_before = json!({
        "agent": expected_before["agent"].as_array().map(|entries| entries.iter().map(|entry| entry.as_str().unwrap_or_default().replace(".pi/", ".ovo/")).collect::<Vec<_>>()),
        "project": expected_before["project"].as_array().map(|entries| entries.iter().map(|entry| entry.as_str().unwrap_or_default().replace(".pi/", ".ovo/")).collect::<Vec<_>>()),
    });
    assert!(
        js_value_eq(&before, &expected_before),
        "{name}: before tree differs\nactual: {before}\nexpected: {expected_before}"
    );

    let agent = AgentDir::new(agent_path.clone());
    let result = agent.check_layout(&cwd);
    let after = json!({ "agent": crate::tree(&agent_path), "project": crate::tree(&cwd) });
    assert!(
        js_value_eq(&before, &after),
        "{name}: ovo changed the layout\nbefore: {before}\nafter: {after}"
    );

    match name {
        "layout/current"
        | "layout/auth-json-present-blocks-auth-migration"
        | "layout/commands-with-prompts-kept" => {
            assert!(result.is_ok(), "{name}: unexpected legacy items {result:?}");
        }
        "layout/oauth-json-and-api-keys" => {
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error.found.as_slice(),
                    [
                        LegacyItem::OAuthJson { .. },
                        LegacyItem::SettingsApiKeys { .. }
                    ]
                ),
                "{name}: {:?}",
                error.found
            );
        }
        "layout/root-sessions-tools-commands" => {
            let error = result.unwrap_err();
            let [
                LegacyItem::RootSessionFiles { paths: sessions },
                LegacyItem::ToolsBinaries { paths: tools },
                LegacyItem::CommandsDir {
                    path: global_commands,
                },
                LegacyItem::CommandsDir {
                    path: project_commands,
                },
            ] = error.found.as_slice()
            else {
                panic!("{name}: unexpected items {:?}", error.found);
            };
            assert_paths(sessions, &[agent_path.join("s1.jsonl")], "session files");
            assert_paths(
                tools,
                &[agent_path.join("tools/fd"), agent_path.join("tools/rg")],
                "tools",
            );
            assert_eq!(
                slash(global_commands),
                slash(&agent_path.join("commands")),
                "global commands path"
            );
            assert_eq!(
                slash(project_commands),
                slash(&cwd.join(".ovo/commands")),
                "project commands path"
            );
        }
        other => panic!("unknown layout vector {other}"),
    }
}

#[test]
fn config_paths_vectors() {
    for case in vector_cases("vectors/config/paths.json") {
        let name = case["name"].as_str().unwrap_or_default();
        if name == "agent-dir/env" {
            let temp = tempfile::tempdir().unwrap_or_else(|e| panic!("agent-dir: tempdir: {e}"));
            let home = temp.path().join("home");
            let actual = case["expected"]["withEnv"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|entry| {
                    let env = entry["env"].as_str().unwrap_or_default();
                    json!({
                        "env": env,
                        "value": slash(AgentDir::resolve(Some(OsStr::new(env)), &home).path())
                            .replace(&slash(&home), "$HOME"),
                    })
                })
                .collect::<Vec<_>>();
            let expected = case["expected"]["withEnv"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|entry| {
                    json!({
                        "env": entry["env"],
                        "value": entry["value"].as_str().unwrap_or_default().replace(".pi/agent", ".ovo/agent"),
                    })
                })
                .collect::<Vec<_>>();
            assert!(
                js_value_eq(
                    &Value::Array(actual.clone()),
                    &Value::Array(expected.clone())
                ),
                "agent env differs\nactual: {}\nexpected: {}",
                Value::Array(actual),
                Value::Array(expected)
            );
            let unset =
                slash(AgentDir::resolve(None, &home).path()).replace(&slash(&home), "$HOME");
            assert_eq!(unset, "$HOME/.ovo/agent");
        } else if name.starts_with("layout/") {
            check_layout_case(&case);
        }
    }
}
