//! Search-vector replay support.

#![expect(
    clippy::print_stderr,
    reason = "the replay must print the required skip note when optional pinned binaries are absent"
)]

use std::path::Path;
use std::sync::Arc;

use ovo_agent::AgentTool;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::support::{CaseRoot, assert_json_eq, execute_tool, expand_root, normalize, setup_files};

pub(crate) fn binaries() -> Option<std::path::PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../3rdparty/tools/bin");
    (path.join("rg").exists() && path.join("fd").exists()).then_some(path)
}

pub(crate) fn require_or_skip() -> Option<std::path::PathBuf> {
    let found = binaries();
    assert!(
        found.is_some() || std::env::var_os("OVO_REQUIRE_SEARCH_TOOLS").is_none(),
        "required search binaries are missing from 3rdparty/tools/bin"
    );
    found
}

pub(crate) fn copy_tools(root: &CaseRoot, binaries: &Path) {
    let bin = root.root.join("agent/bin");
    std::fs::create_dir_all(&bin).expect("agent bin");
    for name in ["rg", "fd"] {
        std::fs::copy(binaries.join(name), bin.join(name)).expect("copy search binary");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(bin.join(name), std::fs::Permissions::from_mode(0o755))
                .expect("binary mode");
        }
    }
}

fn ordered(result: Value, order: Option<&str>) -> Value {
    let Some(order) = order else { return result };
    let Some(object) = result.as_object() else {
        return result;
    };
    let Some(first) = object
        .get("content")
        .and_then(Value::as_array)
        .and_then(|content| content.first())
    else {
        return result;
    };
    let Some(text) = first.get("text").and_then(Value::as_str) else {
        return result;
    };
    let (listing, notice) = text
        .rfind("\n\n[")
        .filter(|_index| text.ends_with(']'))
        .map_or((text.to_owned(), Value::Null), |index| {
            (text[..index].to_owned(), json!(text[index + 2..]))
        });
    let lines = listing.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let mut details = object.get("details").cloned().unwrap_or(Value::Null);
    if order == "count"
        && let Some(truncation) = details.get_mut("truncation").and_then(Value::as_object_mut)
    {
        truncation.shift_remove("content");
    }
    let transformed = if order == "sorted" {
        let mut sorted = lines.clone();
        sorted.sort();
        json!({"type":"text","lines":sorted,"notice":notice})
    } else {
        json!({"type":"text","lineCount":lines.len(),"notice":notice})
    };
    json!({"content":[transformed],"details":details})
}

pub(crate) async fn run_search_case(case: &Value) {
    let name = case["name"].as_str().expect("case name");
    let Some(binaries) = require_or_skip() else {
        eprintln!("skipping search vector {name}: pinned rg/fd unavailable");
        return;
    };
    let input = case.get("input").expect("input");
    let root = CaseRoot::new();
    if input.get("noBinaries") != Some(&Value::Bool(true)) {
        copy_tools(&root, &binaries);
    }
    if let Some(setup) = input.get("setup").and_then(Value::as_array) {
        let expanded = expand_root(&Value::Array(setup.clone()), &root.root_string());
        setup_files(&root.root, expanded.as_array().expect("setup array"));
    }
    let executor = Arc::new(ovo_tools::LocalExecutor::new());
    let mut context = crate::support::make_context(&root, input, executor);
    if input.get("noBinaries") == Some(&Value::Bool(true)) {
        context = context.with_env_base(ovo_tools::EnvBase::Explicit(vec![(
            std::ffi::OsString::from("PATH"),
            std::ffi::OsString::from("/usr/bin:/bin"),
        )]));
    }
    let tool_name = input.get("tool").and_then(Value::as_str).expect("tool");
    let tool: Arc<dyn AgentTool> = match tool_name {
        "grep" => Arc::new(ovo_tools::GrepTool::new(&context)),
        "find" => Arc::new(ovo_tools::FindTool::new(&context)),
        "ls" => Arc::new(ovo_tools::LsTool::new(&context)),
        "powershell" => Arc::new(ovo_tools::PowerShellTool::new(&context)),
        _ => panic!("unknown search tool"),
    };
    let params = expand_root(input.get("params").expect("params"), &root.root_string());
    let token = CancellationToken::new();
    if input.get("abort").and_then(Value::as_str) == Some("before") {
        token.cancel();
    }
    let outcome = execute_tool(tool, params, token, false).await;
    let mut actual = Map::new();
    if let Some(result) = outcome.result {
        let order = input.get("order").and_then(Value::as_str);
        actual.insert(String::from("result"), ordered(result, order));
    }
    if let Some(error) = outcome.error {
        actual.insert(String::from("error"), Value::String(error));
    }
    let actual = normalize(&Value::Object(actual), &root.root_string());
    assert_json_eq(name, "result", &actual, &case["expected"]);
}
