//! PowerShell vector replay.

use ovo_testkit::support::vector_cases;

/// parity: TOOLS-POWERSHELL
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn powershell_vectors() {
    for case in vector_cases("vectors/tools/powershell.json") {
        crate::search_support::run_search_case(&case).await;
    }
}
