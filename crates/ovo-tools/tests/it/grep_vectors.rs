//! Grep vector replay.

use ovo_testkit::support::vector_cases;

/// parity: TOOLS-GREP
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grep_vectors() {
    for case in vector_cases("vectors/tools/grep.json") {
        crate::search_support::run_search_case(&case).await;
    }
}
