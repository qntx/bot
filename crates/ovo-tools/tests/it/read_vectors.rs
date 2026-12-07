//! Read tool vector replay.
use ovo_testkit::support::vector_cases;
use serde_json::Value;

use crate::support::{assert_json_eq, run_tool_case};

fn image_processing_actual(name: &str, actual: &Value) -> bool {
    let Some(result) = actual.get("result") else {
        return false;
    };
    let Some(content) = result.get("content").and_then(Value::as_array) else {
        return false;
    };
    let text = content
        .first()
        .and_then(|block| block.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if name.starts_with("image-bmp") {
        return content.len() == 1
            && text
                == "Read image file [image/bmp]\n[Image omitted: could not be converted to a supported inline image format.]";
    }
    if name == "image-corrupt-png" {
        // ovo does not decode image bodies: a structurally small PNG with a bad
        // body passes through as bytes even though upstream's Photon pipeline rejects it.
        return content.len() == 2
            && text == "Read image file [image/png]"
            && content.get(1).and_then(|block| block.get("type"))
                == Some(&Value::String(String::from("image")));
    }
    content.len() == 1
        && text.starts_with("Read image file [image/")
        && text
            .ends_with("\n[Image omitted: could not be resized below the inline image size limit.]")
}

/// parity: TOOLS-READ
#[tokio::test(flavor = "multi_thread")]
async fn read_vectors() {
    for case in vector_cases("vectors/tools/read.json") {
        let name = case["name"].as_str().expect("case name").to_owned();
        let (actual, _root) = run_tool_case(&case, "read").await;
        if case
            .get("classes")
            .and_then(Value::as_array)
            .is_some_and(|classes| classes.iter().any(|class| class == "image-processing"))
        {
            assert!(
                image_processing_actual(&name, &actual),
                "{name}: not ovo's documented image result\n{actual}"
            );
            assert_json_eq(&name, "files", &actual["files"], &case["expected"]["files"]);
        } else {
            assert_json_eq(&name, "result", &actual, &case["expected"]);
        }
    }
}
