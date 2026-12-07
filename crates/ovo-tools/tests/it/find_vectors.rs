//! Find vector replay.

use ovo_testkit::support::vector_cases;

/// parity: TOOLS-FIND
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn find_vectors() {
    for case in vector_cases("vectors/tools/find.json") {
        crate::search_support::run_search_case(&case).await;
    }
}
