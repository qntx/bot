//! RUNTIME-QUEUE action-vector replay.

use ovo_testkit::support::vector_cases;

/// Action-driven queue cases need real time: upstream's `tokensPerSecond`
/// pacing intentionally interleaves subscription actions with streamed output,
/// so paused Tokio time cannot replay them.
///
/// parity: RUNTIME-QUEUE
#[tokio::test(flavor = "current_thread")]
async fn harness_queue_vectors() {
    for case in vector_cases("vectors/harness/session.json") {
        if case
            .get("name")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| name.starts_with("queue-"))
        {
            super::session_vectors::run_case(&case).await;
        }
    }
}
