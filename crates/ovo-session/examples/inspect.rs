//! Inspect a session file: print the entry tree and the projected context.
//!
//! Usage: `cargo run -p ovo-session --example inspect -- <file.jsonl>`

#![allow(
    unused_crate_dependencies,
    reason = "an example only needs ovo-session, ovo-ai and serde_json"
)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the example prints the inspection to stdout and errors to stderr"
)]

use std::process::ExitCode;

use serde_json::Value;

use ovo_session::{NewSessionOptions, Session, SessionTree, Sources, SystemSources};

fn text_preview(map: &serde_json::Map<String, Value>) -> String {
    let content = map
        .get("message")
        .and_then(|message| message.get("content"))
        .cloned()
        .or_else(|| map.get("content").cloned())
        .or_else(|| map.get("summary").cloned());
    match content {
        Some(Value::String(text)) => text.chars().take(60).collect(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(60)
            .collect(),
        _ => String::new(),
    }
}

/// Print the tree depth-first with an explicit stack: session paths can be
/// far deeper than the call stack.
fn print_tree(tree: &SessionTree<'_>) {
    let mut stack: Vec<(usize, usize)> = tree.roots().iter().rev().map(|root| (*root, 1)).collect();
    while let Some((index, depth)) = stack.pop() {
        let Some(node) = tree.node(index) else {
            continue;
        };
        let entry = node.entry;
        let id = entry.id().unwrap_or("?");
        let kind = entry.entry_type().unwrap_or("?");
        let label = node
            .label
            .map(|label| format!(" [{label}]"))
            .unwrap_or_default();
        let preview = text_preview(entry.as_map());
        let preview = if preview.is_empty() {
            String::new()
        } else {
            format!("  {preview}")
        };
        println!("{}{id} {kind}{label}{preview}", "  ".repeat(depth));
        for child in node.children.iter().rev() {
            stack.push((*child, depth + 1));
        }
    }
}

fn run(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let records = ovo_session::parse_session_lines(&text);
    if records.is_empty() {
        return Err(format!("{path}: no session records"));
    }
    let cwd = records
        .first()
        .and_then(|header| header.get("cwd"))
        .and_then(Value::as_str)
        .unwrap_or("/")
        .to_owned();
    let sources: std::sync::Arc<dyn Sources> = std::sync::Arc::new(SystemSources);
    let session = Session::from_records(&cwd, NewSessionOptions::default(), records, sources)
        .map_err(|error| format!("{path}: {error}"))?;

    println!("session {} ({})", session.session_id(), session.cwd());
    println!("tree:");
    print_tree(&session.tree());

    println!("context:");
    let context = session.build_session_context();
    for message in &context.messages {
        let map = message.as_map();
        let role = map.get("role").and_then(Value::as_str).unwrap_or("?");
        let content = match map.get("content") {
            Some(Value::String(inline)) => inline.to_owned(),
            Some(Value::Array(blocks)) => blocks
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        };
        println!("  {role}: {}", content.chars().take(80).collect::<String>());
    }
    println!(
        "thinking level: {}, model: {}",
        context.thinking_level,
        context.model.map_or_else(
            || "none".to_owned(),
            |model| format!("{}/{}", model.provider, model.model_id)
        )
    );
    Ok(())
}

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: inspect <file.jsonl>");
        return ExitCode::from(1);
    };
    match run(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}
