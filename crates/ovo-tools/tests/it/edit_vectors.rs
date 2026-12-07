//! Edit tool vector replay.
use ovo_testkit::support::vector_cases;

use crate::support::{assert_json_eq, run_tool_case};

/// parity: TOOLS-EDIT
#[tokio::test(flavor = "multi_thread")]
async fn edit_vectors() {
    for case in vector_cases("vectors/tools/edit.json") {
        let name = case["name"].as_str().expect("case name").to_owned();
        let (actual, _root) = run_tool_case(&case, "edit").await;
        assert_json_eq(&name, "result", &actual, &case["expected"]);
        // `prepareArguments` rebuilds the object: its key order is upstream's.
        assert_eq!(
            ovo_ai::json::to_string(&actual["prepared"]).ok(),
            ovo_ai::json::to_string(&case["expected"]["prepared"]).ok(),
            "{name}: prepared key order"
        );
    }
}
