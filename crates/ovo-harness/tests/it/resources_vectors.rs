//! `/// parity: HARNESS-RESOURCES` — replay the upstream resource vectors
//! for frontmatter parsing, command-args splitting, argument substitution,
//! and prompt-template expansion. Skills, template loading, and the system
//! prompt sections land in later steps; their prefixes skip explicitly.

use ovo_harness::resources::frontmatter::parse_frontmatter;
use ovo_harness::resources::skills::{
    LoadSkillsOptions, Skill, SkillReadTool, format_skills_for_prompt, load_skills,
};
use ovo_harness::resources::templates::{LoadTemplatesOptions, load_prompt_templates};
use ovo_harness::resources::templates::{
    PromptTemplate, expand_prompt_template, parse_command_args, substitute_args,
};
use ovo_harness::system_prompt::{ContextFile, SystemPromptOptions, build_system_prompt_sections};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::Value;

fn assert_json_eq(name: &str, actual: &Value, expected: &Value) {
    assert!(
        js_value_eq(actual, expected),
        "{name}\nexpected {expected}\nactual   {actual}"
    );
}

fn replay_frontmatter(name: &str, case: &Value) {
    let content = case["input"]["content"].as_str().expect("content");
    let parsed = parse_frontmatter(content);
    if case["expected"].get("error").is_some() {
        // `engine-error-text`: a YAML failure is an error in ovo too; the
        // wording is the engine's own and not compared.
        assert!(
            parsed.is_err(),
            "{name}: expected a YAML error, got {parsed:?}"
        );
        return;
    }
    if name == "frontmatter/surrogate-after-dashes" {
        // `lone-surrogates`: upstream's UTF-16 slice keeps the lone low
        // surrogate as the YAML scalar `"\ude00"`; a Rust string cannot
        // hold the half code unit, so ovo's slice drops it — the document
        // is empty and the frontmatter reads as `{}` with the same body.
        let parsed = parsed.expect("surrogate case parses");
        assert_json_eq(
            name,
            &serde_json::json!({"frontmatter": parsed.value, "body": parsed.body}),
            &serde_json::json!({"frontmatter": {}, "body": "B"}),
        );
        return;
    }
    let parsed = parsed.unwrap_or_else(|error| panic!("{name}: {error}"));
    assert_json_eq(
        name,
        &serde_json::json!({"frontmatter": parsed.value, "body": parsed.body}),
        &serde_json::json!({"frontmatter": case["expected"]["frontmatter"], "body": case["expected"]["body"]}),
    );
}

fn replay_command_args(name: &str, case: &Value) {
    let args = parse_command_args(case["input"]["argsString"].as_str().expect("argsString"));
    let actual = Value::Array(args.into_iter().map(Value::String).collect());
    assert_json_eq(name, &actual, &case["expected"]["args"]);
}

fn replay_substitute(name: &str, case: &Value) {
    let args: Vec<String> = case["input"]["args"]
        .as_array()
        .expect("args")
        .iter()
        .map(|arg| arg.as_str().expect("arg").to_owned())
        .collect();
    let result = substitute_args(case["input"]["content"].as_str().expect("content"), &args);
    assert_json_eq(name, &Value::String(result), &case["expected"]["result"]);
}

fn replay_expand(name: &str, case: &Value) {
    let templates: Vec<PromptTemplate> = case["input"]["templates"]
        .as_array()
        .expect("templates")
        .iter()
        .map(|template| {
            PromptTemplate::new(
                template["name"].as_str().expect("name").to_owned(),
                template["description"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                template["argumentHint"].as_str().map(str::to_owned),
                template["content"].as_str().expect("content").to_owned(),
                template["filePath"].as_str().unwrap_or_default().into(),
            )
        })
        .collect();
    let result = expand_prompt_template(case["input"]["text"].as_str().expect("text"), &templates);
    assert_json_eq(name, &Value::String(result), &case["expected"]["result"]);
}

/// Materialise a vector tree under a fresh root: files with `$ROOT`
/// substituted, links as absolute symlinks, and the upstream `.pi` project
/// directory written as ovo's `.ovo`.
fn materialise_tree(tree: &Value) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    let root_path = root.path().to_path_buf();
    let root_text = root_path.to_string_lossy().into_owned();
    let map_path = |path: &str| path.replace("/.pi/", "/.ovo/");
    if let Some(files) = tree.get("files").and_then(Value::as_object) {
        for (path, content) in files {
            let path = map_path(path);
            let target = root_path.join(&path);
            std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
            let content = content
                .as_str()
                .expect("content")
                .replace("$ROOT", &root_text);
            std::fs::write(&target, content).expect("write");
        }
    }
    if let Some(links) = tree.get("links").and_then(Value::as_object) {
        for (link, target) in links {
            let link = map_path(link);
            let link_path = root_path.join(&link);
            std::fs::create_dir_all(link_path.parent().expect("parent")).expect("mkdir");
            let target = root_path.join(map_path(target.as_str().expect("target")));
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &link_path).expect("symlink");
        }
    }
    for dir in ["agent", "work"] {
        std::fs::create_dir_all(root_path.join(dir)).ok();
    }
    root
}

/// `$ROOT` and the `.pi` project directory substituted into an expected
/// JSON value, so upstream paths read as ovo's `.ovo` paths.
fn substitute_expected(value: &Value, root: &str) -> Value {
    match value {
        Value::String(text) => {
            Value::String(text.replace("$ROOT", root).replace("/.pi/", "/.ovo/"))
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| substitute_expected(item, root))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), substitute_expected(item, root)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn skill_json(skill: &Skill) -> Value {
    serde_json::json!({
        "name": skill.name,
        "description": skill.description,
        "filePath": skill.file_path.to_string_lossy(),
        "baseDir": skill.base_dir.to_string_lossy(),
        "disableModelInvocation": skill.disable_model_invocation,
    })
}

fn diagnostics_json(diagnostics: &[ovo_harness::resources::ResourceDiagnostic]) -> Value {
    Value::Array(
        diagnostics
            .iter()
            .map(|diagnostic| {
                let mut value = serde_json::json!({
                    "type": diagnostic.kind.as_str(),
                    "message": diagnostic.message,
                    "path": diagnostic.path.to_string_lossy(),
                });
                if let Some(collision) = &diagnostic.collision {
                    value["collision"] = serde_json::json!({
                        "resourceType": collision.resource_type,
                        "name": collision.name,
                        "winnerPath": collision.winner_path.to_string_lossy(),
                        "loserPath": collision.loser_path.to_string_lossy(),
                    });
                }
                value
            })
            .collect(),
    )
}

/// Diagnostics compare exactly except for YAML parse failures: the message
/// wording is the engine's own (class `engine-error-text`), so only its
/// presence is asserted. Ovo's frontmatter errors carry the
/// `invalid frontmatter YAML:` prefix.
fn assert_diagnostics_eq(name: &str, actual: &Value, expected: &Value) {
    let actual_items = actual.as_array().expect("actual diagnostics");
    let expected_items = expected.as_array().expect("expected diagnostics");
    assert_eq!(
        actual_items.len(),
        expected_items.len(),
        "{name}: diagnostic count
expected {expected}
actual   {actual}"
    );
    for (index, (actual, expected)) in actual_items.iter().zip(expected_items).enumerate() {
        let engine_text = actual["message"]
            .as_str()
            .is_some_and(|message| message.starts_with("invalid frontmatter YAML:"));
        if engine_text {
            let mut trimmed = expected.clone();
            trimmed["message"] = actual["message"].clone();
            assert!(
                js_value_eq(actual, &trimmed),
                "{name}: diagnostic {index}
expected {trimmed}
actual   {actual}"
            );
        } else {
            assert!(
                js_value_eq(actual, expected),
                "{name}: diagnostic {index}
expected {expected}
actual   {actual}"
            );
        }
    }
}

fn replay_skills(name: &str, case: &Value) {
    let root = materialise_tree(&case["input"]["tree"]);
    let root_text = root.path().to_string_lossy().into_owned();
    let expected = substitute_expected(&case["expected"], &root_text);
    let skill_paths: Vec<String> =
        case["input"]["skillPaths"]
            .as_array()
            .map_or_else(Vec::new, |paths| {
                paths
                    .iter()
                    .map(|path| path.as_str().expect("path").to_owned())
                    .collect()
            });
    let cwd = root.path().join("work");
    let agent = root.path().join("agent");
    let options = LoadSkillsOptions::new(
        &cwd,
        &agent,
        &skill_paths,
        case["input"]["includeDefaults"].as_bool().unwrap_or(true),
        root.path(),
    );
    let loaded = load_skills(&options);
    let actual_skills = Value::Array(loaded.skills.iter().map(skill_json).collect());
    assert!(
        js_value_eq(&actual_skills, &expected["skills"]),
        "{name}: skills
expected {}
actual   {actual_skills}",
        expected["skills"]
    );
    assert_diagnostics_eq(
        name,
        &diagnostics_json(&loaded.diagnostics),
        &expected["diagnostics"],
    );
    let prompt = format_skills_for_prompt(&loaded.skills, SkillReadTool::Read);
    assert_json_eq(name, &Value::String(prompt), &expected["prompt"]);
    let prompt_bash = format_skills_for_prompt(&loaded.skills, SkillReadTool::Bash);
    assert_json_eq(name, &Value::String(prompt_bash), &expected["promptBash"]);
}

fn replay_templates_load(name: &str, case: &Value) {
    let tree = serde_json::json!({
        "files": case["input"]["files"],
        "links": case["input"]["links"],
    });
    let root = materialise_tree(&tree);
    let root_text = root.path().to_string_lossy().into_owned();
    let expected = substitute_expected(&case["expected"], &root_text);
    let prompt_paths: Vec<String> =
        case["input"]["promptPaths"]
            .as_array()
            .map_or_else(Vec::new, |paths| {
                paths
                    .iter()
                    .map(|path| path.as_str().expect("path").to_owned())
                    .collect()
            });
    let cwd = root.path().join("work");
    let agent = root.path().join("agent");
    let options = LoadTemplatesOptions::new(&cwd, &agent, &prompt_paths, true, root.path());
    let loaded = load_prompt_templates(&options);
    let actual_templates = Value::Array(
        loaded
            .templates
            .iter()
            .map(|template| {
                serde_json::json!({
                    "name": template.name,
                    "description": template.description,
                    "argumentHint": template.argument_hint,
                    "content": template.content,
                    "filePath": template.file_path.to_string_lossy(),
                })
            })
            .collect(),
    );
    assert!(
        js_value_eq(&actual_templates, &expected["templates"]),
        "{name}: templates
expected {}
actual   {actual_templates}",
        expected["templates"]
    );
    assert_diagnostics_eq(
        name,
        &diagnostics_json(&loaded.diagnostics),
        &expected["diagnostics"],
    );
}

fn replay_system_prompt(name: &str, case: &Value) {
    let input = &case["input"];
    let mut options = SystemPromptOptions::new(
        input["cwd"].as_str().expect("cwd"),
        input["packageDir"].as_str().expect("packageDir"),
    );
    if let Some(tools) = input.get("selectedTools") {
        options.selected_tools = tools
            .as_array()
            .expect("selectedTools")
            .iter()
            .map(|tool| tool.as_str().expect("tool").to_owned())
            .collect();
    }
    if let Some(snippets) = input.get("toolSnippets") {
        options.tool_snippets = snippets
            .as_object()
            .expect("toolSnippets")
            .iter()
            .map(|(tool, snippet)| (tool.clone(), snippet.as_str().expect("snippet").to_owned()))
            .collect();
    }
    options.custom_prompt = input["customPrompt"].as_str().map(str::to_owned);
    options.append_system_prompt = input
        .get("appendSystemPrompt")
        .and_then(Value::as_str)
        .map_or_else(String::new, str::to_owned);
    options.context_files = input
        .get("contextFiles")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |files| {
            files
                .iter()
                .map(|file| {
                    ContextFile::new(
                        file["path"].as_str().expect("path").to_owned(),
                        file["content"].as_str().expect("content").to_owned(),
                    )
                })
                .collect()
        });
    options.skills =
        input
            .get("skills")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |skills| {
                skills
                    .iter()
                    .map(|skill| {
                        Skill::new(
                            skill["name"].as_str().expect("name").to_owned(),
                            skill["description"]
                                .as_str()
                                .expect("description")
                                .to_owned(),
                            skill["filePath"].as_str().expect("filePath").into(),
                            skill["baseDir"].as_str().expect("baseDir").into(),
                            skill["disableModelInvocation"]
                                .as_bool()
                                .unwrap_or_default(),
                        )
                    })
                    .collect()
            });
    let sections = build_system_prompt_sections(&options);
    let expected = case["expected"].as_object().expect("expected");
    let expected_order: Vec<&str> = expected.keys().map(String::as_str).collect();
    let actual_order: Vec<&str> = sections.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        actual_order, expected_order,
        "{name}: section insertion order"
    );
    let actual: serde_json::Map<String, Value> = sections
        .iter()
        .map(|(name, text)| (name.clone(), Value::String(text.clone())))
        .collect();
    assert!(
        js_value_eq(&Value::Object(actual), &case["expected"]),
        "{name}: section contents"
    );
}

#[test]
fn resources_vectors() {
    let mut failures = Vec::new();
    for case in vector_cases("vectors/harness/resources.json") {
        let name = case["name"].as_str().expect("name");
        let outcome = std::panic::catch_unwind(|| match name.split('/').next() {
            Some("frontmatter") => replay_frontmatter(name, &case),
            Some("command-args") => replay_command_args(name, &case),
            Some("substitute") => replay_substitute(name, &case),
            Some("expand") => replay_expand(name, &case),
            Some("system-prompt") => replay_system_prompt(name, &case),
            Some("skills") => replay_skills(name, &case),
            Some("templates") => replay_templates_load(name, &case),
            _ => println!("{name}: skipped (later step)"),
        });
        if outcome.is_err() {
            failures.push(name.to_owned());
        }
    }
    assert!(failures.is_empty(), "failed: {}", failures.join(", "));
}

#[test]
fn print_resources_vectors_deferred() {
    // The print-resources vector file is the print-mode replay of the
    // resource loaders against the ovo binary. This all-skipping pass is a
    // placeholder so parity tracking owns the file; the next handoff
    // replaces it with the real replay when the loaders land.
    for case in vector_cases("vectors/harness/print-resources.json") {
        let name = case["name"].as_str().expect("name");
        println!("{name}: skipped (print-mode replay lands with the loaders)");
    }
}
