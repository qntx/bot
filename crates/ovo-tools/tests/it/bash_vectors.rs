//! Bash vector replay.

use ovo_testkit::support::vector_cases;
use serde_json::Value;

use crate::support::{assert_json_eq, run_tool_case};

async fn run_case(case: &Value) {
    let name = case["name"].as_str().expect("case name");
    let (actual, _root) = run_tool_case(case, "bash").await;
    assert_json_eq(name, "result", &actual, &case["expected"]);
}

/// parity: TOOLS-BASH
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bash_real_vectors() {
    for case in vector_cases("vectors/tools/bash.json") {
        if case["input"].get("script").is_none() {
            run_case(&case).await;
        }
    }
}

/// parity: TOOLS-BASH
#[tokio::test(start_paused = true)]
async fn bash_scripted_vectors() {
    for case in vector_cases("vectors/tools/bash.json") {
        if case["input"].get("script").is_some() {
            run_case(&case).await;
        }
    }
}
