//! Write tool vector replay.
use ovo_testkit::support::vector_cases;

use crate::support::{assert_json_eq, run_tool_case};

/// parity: TOOLS-WRITE
#[tokio::test(flavor = "multi_thread")]
async fn write_vectors() {
    for case in vector_cases("vectors/tools/write.json") {
        let name = case["name"].as_str().expect("case name").to_owned();
        let (actual, _root) = run_tool_case(&case, "write").await;
        assert_json_eq(&name, "result", &actual, &case["expected"]);
    }
}
