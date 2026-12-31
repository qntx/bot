//! `/// parity: JSON-EVENTS` and `/// parity: JSON-MODE` — replay the
//! upstream JSON-mode vectors against the compiled `ovo` binary.

#![expect(
    clippy::tests_outside_test_module,
    clippy::print_stdout,
    reason = "the vector replay orchestrates subprocesses against frozen shapes"
)]

mod common;

use serde_json::{Value, json};

fn run_acceptance(acceptance: &str) {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/json.json");
    let selected: Vec<Value> = cases
        .into_iter()
        .filter(|case| {
            case.get("input")
                .and_then(|input| input.get("acceptance"))
                .and_then(Value::as_str)
                == Some(acceptance)
        })
        .collect();
    assert!(!selected.is_empty(), "no {acceptance} cases");
    let mut failures = Vec::new();
    for case in &selected {
        if let Err(failure) = common::run_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}

/// parity: JSON-EVENTS
#[test]
fn json_events_match_pi() {
    run_acceptance("events");
}

/// parity: JSON-MODE
#[test]
fn json_mode_matches_pi() {
    run_acceptance("mode");
}

#[test]
fn json_comparison_rejects_null_fields_and_crlf() {
    for actual in ["{\"message\":null}\n", "{\"partial\":null}\n", "{}\r\n"] {
        let mut diffs = Vec::new();
        common::compare_json_stdout(
            "stdout",
            actual,
            "{}\n",
            std::path::Path::new("/root"),
            "encoded",
            &mut diffs,
        );
        assert!(!diffs.is_empty(), "accepted {actual:?}");
    }
}

#[test]
fn duration_presence_aligns_only_when_expected_is_numeric() {
    let expected = json!({"m": {"role": "assistant", "stopReason": "aborted", "durationMs": 12}});
    let mut absent = json!({"m": {"role": "assistant", "stopReason": "aborted"}});
    common::align_duration_presence(&mut absent, &expected);
    common::mask(&mut absent, false);
    let mut expected_masked = expected.clone();
    common::mask(&mut expected_masked, false);
    assert_eq!(absent, expected_masked, "absent actual aligns to the mask");

    let mut present = json!({"m": {"role": "assistant", "stopReason": "aborted", "durationMs": 4}});
    let expected_absent = json!({"m": {"role": "assistant", "stopReason": "aborted"}});
    common::align_duration_presence(&mut present, &expected_absent);
    assert!(
        present.get("m").and_then(|m| m.get("durationMs")).is_some(),
        "a present actual is never removed"
    );

    let mut unrelated = json!({"m": {"role": "user"}});
    let expected_without = json!({"m": {"role": "user"}});
    common::align_duration_presence(&mut unrelated, &expected_without);
    assert!(
        unrelated
            .get("m")
            .and_then(|m| m.get("durationMs"))
            .is_none(),
        "no insertion where expected lacks durationMs"
    );
}
