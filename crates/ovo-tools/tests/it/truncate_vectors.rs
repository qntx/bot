//! Truncation vector replay.
use ovo_testkit::support::vector_cases;
use ovo_tools::{TruncationOptions, format_size, truncate_head, truncate_line, truncate_tail};
use serde_json::{Value, json};

use crate::support::{assert_json_eq, compact_large, spec_bytes};

/// parity: TOOLS-TRUNCATE
#[test]
fn truncate_vectors() {
    for case in vector_cases("vectors/tools/truncate.json") {
        let name = case["name"].as_str().expect("case name");
        let input = &case["input"];
        let expected = &case["expected"];
        match input["fn"].as_str().expect("fn") {
            "truncateHead" | "truncateTail" => {
                if name.starts_with("slice/") {
                    continue;
                }
                let content = String::from_utf8_lossy(&spec_bytes(&input["content"])).into_owned();
                let mut options = TruncationOptions::default();
                if let Some(value) = input.get("options") {
                    options.max_lines = value
                        .get("maxLines")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize);
                    options.max_bytes = value
                        .get("maxBytes")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize);
                }
                let result = if input["fn"] == "truncateHead" {
                    truncate_head(&content, options)
                } else {
                    truncate_tail(&content, options)
                };
                let actual = compact_large(&serde_json::to_value(result).expect("truncation json"));
                assert_json_eq(name, "truncation", &actual, expected);
            }
            "truncateLine" => {
                let max = input.get("maxChars").and_then(Value::as_u64).unwrap_or(500) as usize;
                let (text, was_truncated) =
                    truncate_line(input["line"].as_str().expect("line"), max);
                assert_json_eq(
                    name,
                    "truncateLine",
                    &json!({"text":text,"wasTruncated":was_truncated}),
                    expected,
                );
            }
            "slice" => {
                // Covered in truncate.rs unit tests, where the private slice
                // helpers are directly callable.
            }
            "formatSize" => {
                let actual = json!({"sizes": input["sizes"].as_array().expect("sizes").iter().map(|size| format_size(size.as_u64().expect("size"))).collect::<Vec<_>>()});
                assert_json_eq(name, "formatSize", &actual, expected);
            }
            other => panic!("unexpected truncation fn {other}"),
        }
    }
}
