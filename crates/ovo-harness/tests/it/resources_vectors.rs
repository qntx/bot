//! `/// parity: HARNESS-RESOURCES` — replay the upstream resource vectors
//! for frontmatter parsing, command-args splitting, argument substitution,
//! and prompt-template expansion. Skills, template loading, and the system
//! prompt sections land in later steps; their prefixes skip explicitly.

use ovo_harness::resources::frontmatter::parse_frontmatter;
use ovo_harness::resources::templates::{
    PromptTemplate, expand_prompt_template, parse_command_args, substitute_args,
};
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
            // skills/, templates/, system-prompt/ land with the loaders and
            // prompt sections in the next steps.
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
